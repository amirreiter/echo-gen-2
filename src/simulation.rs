use std::{cell::RefCell, f32, sync::Arc};
use thread_local::ThreadLocal;

use obvhs::{
    cwbvh::CwBvh,
    ray::{Ray, RayHit},
    rt_triangle::RtTriangle,
    traverse,
};
use rayon::iter::ParallelIterator;

use crate::{
    cascademap::CascadeMap,
    frequency::SimulationFrequency,
    microphone::{self, Microphone},
    shared::{FibonacciSphere, Vector3, normalize_audio_64},
    uspace::USpace,
};

pub const SPEED_OF_SOUND: f32 = 343.0;
pub const SAMPLE_RATE: f32 = 48_000.0;

pub fn trace<F>(
    space: &USpace,
    mesh_accelerator: &CwBvh,
    microphone: &Microphone,
    in_ray: &Ray,
    ir_buffer: &RefCell<Vec<f32>>,
    cascade_buffer: Option<&RefCell<Vec<(u32, u32, f32)>>>,
    cascade_map: Option<&CascadeMap>,
    energy: f32,
    distance_traveled: f32,
) where
    F: SimulationFrequency,
{
    if energy < 0.0001 {
        return;
    }

    let ray_hit = traverse_accelerator(space, in_ray);

    if ray_hit.t == f32::INFINITY {
        // println!("ESCAPEE!");
        return;
    }

    let ray_hit_triangle = &space.mesh.faces
        [mesh_accelerator.primitive_indices[ray_hit.primitive_id as usize] as usize];
    let ray_hit_position = in_ray.origin + in_ray.direction * ray_hit.t;
    let ray_hit_material = space.mesh.materials[ray_hit_triangle.material_index];
    let ray_hit_absorption_coefficent = F::get_material_ac(&ray_hit_material);

    let distance_traveled = distance_traveled + ray_hit.t as f32;

    // Get late reflections from cascade map
    if let Some(cascade_map) = cascade_map {
        let late_reflection_multiplier = energy
            // * (1.0 - ray_hit_absorption_coefficent as f32)
            * F::air_absorption().powf(ray_hit.t) as f32;

        let late_reflection_offset = ((distance_traveled / SPEED_OF_SOUND) * SAMPLE_RATE) as isize;

        let closest_cascade_point_index = cascade_map
            .keys_sorted
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                a.distance(ray_hit_position)
                    .partial_cmp(&b.distance(ray_hit_position))
                    .unwrap()
            })
            .map(|(i, _)| i)
            .unwrap();

        let mut ir_buffer_handle = cascade_buffer.unwrap().borrow_mut();

        if late_reflection_multiplier > f32::EPSILON * 2.0 {
            ir_buffer_handle.push((
                closest_cascade_point_index as u32,
                late_reflection_offset as u32,
                late_reflection_multiplier,
            ));
        }
    }

    // Microphone path
    let distance_to_microphone = ray_hit_position.distance(microphone.position) as f32;
    let direction_to_microphone = (microphone.position - ray_hit_position).normalize();

    let mut mic_ray = Ray::new_inf(ray_hit_position, direction_to_microphone);

    let mic_ray_hit = traverse_accelerator(space, &mut mic_ray);
    if mic_ray_hit.t > distance_to_microphone as f32 {
        let mut buffer = ir_buffer.borrow_mut();
        let delay = (((distance_to_microphone + distance_traveled) / SPEED_OF_SOUND) * SAMPLE_RATE)
            as usize;

        let mut normal = ray_hit_triangle.normal;

        // Ensure the normal faces against the incoming ray
        if mic_ray.direction.dot(normal) > 0.0 {
            normal = -normal;
        }

        let angle_to_mic = mic_ray.direction.angle_between(normal) as f32;

        if delay >= buffer.len() {
            // println!("Tried to write audio outside the existing audio buffer.");
        } else {
            let impulse = energy
                * (1.0 - ray_hit_absorption_coefficent) as f32
                * angle_to_mic.cos().abs()
                * (F::air_absorption() as f32).powf(distance_to_microphone);

            buffer[delay] += impulse * microphone.calculate_response(&mic_ray, F::hz()) as f32;
        }
    }
    // END Microphone path

    let air_absorption = F::air_absorption().powf(ray_hit.t);

    // Specular branch.
    let mut normal = ray_hit_triangle.normal;
    if in_ray.direction.dot(normal) > 0.0 {
        normal = -normal; // Flip to oppose incoming ray
    }

    let specular_ray_dir = in_ray.direction.reflect(normal);

    trace::<F>(
        space,
        mesh_accelerator,
        microphone,
        &mut Ray::new_inf(
            ray_hit_position + specular_ray_dir * 0.001,
            specular_ray_dir,
        ),
        ir_buffer,
        cascade_buffer,
        cascade_map,
        energy * (1.0 - ray_hit_absorption_coefficent as f32) * air_absorption as f32,
        distance_traveled,
    );
}

pub fn generate_energy_graph<F: SimulationFrequency>(
    space: &mut USpace,
    microphone: &Microphone,
    speaker: &Vector3,
    samples: u64,
    cascade_map: Option<&CascadeMap>,
) -> (Vec<f32>, Vec<(u32, u32, f32)>) {
    let mesh_accelerator = if space.accelerator.is_some() {
        space.accelerator.as_ref().unwrap()
    } else {
        space.build_accelerator();
        space.accelerator.as_ref().unwrap()
    };

    let source_rays = FibonacciSphere::new(samples);

    let local_ir_buffer: Arc<ThreadLocal<RefCell<Vec<f32>>>> = Arc::new(ThreadLocal::new());
    let local_cascade_buffer: Arc<ThreadLocal<Option<RefCell<Vec<(u32, u32, f32)>>>>> =
        Arc::new(ThreadLocal::new());

    source_rays.into_par_iter().for_each_init(
        || (local_ir_buffer.clone(), local_cascade_buffer.clone()),
        |(local_ir_buffer, local_cascade_buffer), dir: Vector3| {
            let mut ray = Ray::new_inf(*speaker, dir);

            let local_buffer =
                local_ir_buffer.get_or(|| RefCell::new(vec![0.0; SAMPLE_RATE as usize * 3]));

            let local_cascade_buffer = local_cascade_buffer
                .get_or(|| {
                    if cascade_map.is_some() {
                        Some(RefCell::new(Vec::new()))
                    } else {
                        None
                    }
                })
                .as_ref();

            trace::<F>(
                space,
                mesh_accelerator,
                microphone,
                &mut ray,
                local_buffer,
                local_cascade_buffer,
                cascade_map,
                1.0,
                0.0,
            );
        },
    );

    // Sum thread_locals by joining all rayon threads.

    let ir_buffers = Arc::try_unwrap(local_ir_buffer).unwrap();
    let mut result = ir_buffers
        .into_iter()
        .map(|v| v.into_inner())
        .fold(None, |acc_opt: Option<Vec<f32>>, current_vec: Vec<f32>| {
            match acc_opt {
                Some(mut acc) => {
                    // Iterate over the current_vec and add its elements to acc
                    for (i, val) in current_vec.into_iter().enumerate() {
                        if i < acc.len() {
                            acc[i] += val;
                        } else {
                            // If current_vec is longer than acc, extend acc
                            acc.push(val);
                        }
                    }
                    Some(acc)
                }
                None => {
                    // If this is the first vector, it becomes the initial accumulator
                    Some(current_vec)
                }
            }
        })
        .unwrap();

    (result, {
        if cascade_map.is_none() {
            vec![]
        } else {
            let cascade_buffers = Arc::try_unwrap(local_cascade_buffer).unwrap();
            let cascade_buffer = cascade_buffers
                .into_iter()
                .filter_map(|b| b)
                .map(|b| b.into_inner())
                .fold(
                    None,
                    |acc_opt: Option<Vec<(u32, u32, f32)>>, current_vec: Vec<(u32, u32, f32)>| {
                        match acc_opt {
                            Some(mut acc) => {
                                acc.extend(&current_vec);
                                Some(acc)
                            }
                            None => {
                                // If this is the first vector, it becomes the initial accumulator
                                Some(current_vec)
                            }
                        }
                    },
                )
                .unwrap();

            cascade_buffer
        }
    })
}

#[inline]
pub fn traverse_accelerator(uspace: &USpace, ray: &Ray) -> RayHit {
    use glam::UVec2;

    let bvh = uspace.accelerator.as_ref().unwrap();

    let mut hit = RayHit::none();
    let mut traverse_ray = ray.clone();
    let mut state = bvh.new_traversal(ray.direction);
    let mut node;

    traverse!(
        bvh,
        node,
        state,
        // Node intersection:
        node.intersect_ray(&traverse_ray, state.oct_inv4),
        // Primitive intersection:
        {
            let tri =
                &uspace.mesh.faces[bvh.primitive_indices[state.primitive_id as usize] as usize];

            let t = RtTriangle::new(tri.vertices[2], tri.vertices[1], tri.vertices[0])
                .intersect(&traverse_ray);
            if t < hit.t && t < traverse_ray.tmax {
                hit.primitive_id = state.primitive_id;
                hit.t = t;
                traverse_ray.tmax = t + 5.0;
            }
        }
    );

    // if hit.t == f32::INFINITY {
    //     // leak!
    //     println!("{} — {}", ray.origin, ray.direction);
    // }

    hit
}
