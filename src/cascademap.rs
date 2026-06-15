use std::{
    cell::RefCell,
    sync::{Arc, Mutex},
    time,
};

use hashbrown::HashMap;
use obvhs::{
    cwbvh::CwBvh,
    ray::{self, Ray, RayHit},
};
use rayon::iter::{
    IntoParallelIterator, IntoParallelRefIterator, IntoParallelRefMutIterator, ParallelBridge,
    ParallelIterator,
};
use thread_local::ThreadLocal;

use crate::{
    frequency::{F_125_HZ, SimulationFrequency},
    microphone::Microphone,
    shared::{
        FibonacciHemisphere, FibonacciSphere, HashableVector3, Vector3, add_with_offset,
        normalize_audio, normalize_audio_64,
    },
    simulation::{SAMPLE_RATE, SPEED_OF_SOUND, traverse_accelerator},
    uspace::USpace,
};

// A compressed IR Vec<f32> using Hashmaps.
struct SparseIR {
    inner: Vec<f32>,
}

impl SparseIR {
    pub fn new() -> Self {
        Self {
            inner: Vec::with_capacity(48_000 * 30),
        }
    }
    pub fn add(&mut self, index: usize, value: f32) -> Option<()> {
        *self.inner.get_mut(index)? += value;
        Some(())
    }
}

pub struct CascadeMap {
    pub keys_sorted: Vec<Vector3>,
    pub irs: HashMap<HashableVector3, Vec<f32>>,
    pub normals: HashMap<HashableVector3, Vector3>,
}

impl CascadeMap {
    pub fn new(
        uspace: &mut USpace,
        microphone: Vector3,
        spatial_resolution: f32,
        reflectance_depth: u8,
        ray_count: u32,
    ) -> Self {
        // Find all cascade points that could possiblity reach the microphone.
        let cascade_points = Self::find_cascade_points(
            uspace,
            microphone,
            spatial_resolution,
            reflectance_depth,
            ray_count,
        );
        let mut inner: HashMap<HashableVector3, Vec<f32>> = HashMap::new();
        let mut normals: HashMap<HashableVector3, Vector3> = HashMap::new();
        cascade_points.iter().for_each(|(p, n)| {
            inner.insert(HashableVector3::from(*p), vec![]);
            normals.insert(HashableVector3::from(*p), *n);
        });

        let mut keys_sorted: Vec<Vector3> = cascade_points.iter().map(|t| t.0).collect();

        keys_sorted.sort_by(|a, b| {
            a.x.partial_cmp(&b.x)
                .unwrap()
                .then(a.y.partial_cmp(&b.y).unwrap())
                .then(a.z.partial_cmp(&b.z).unwrap())
        });

        Self {
            keys_sorted,
            irs: inner,
            normals,
        }
    }

    pub fn bake<F: SimulationFrequency>(
        &mut self,
        uspace: &USpace,
        reflectance_depth: u8,
        ray_count: u32,
    ) {
        let mesh_accelerator = uspace.accelerator.as_ref().unwrap();

        let mut old_irs: HashMap<HashableVector3, Vec<f32>> = std::mem::take(&mut self.irs);
        let mut new_irs: HashMap<HashableVector3, Vec<f32>> = HashMap::new();

        let mut accumulated_irs: HashMap<HashableVector3, Vec<f32>> = HashMap::new();
        old_irs.keys().for_each(|k| {
            accumulated_irs.insert(*k, old_irs.get(k).unwrap().clone());
        });

        // let ray_count_multiplier = (ray_count as f32 - 0.0) / (ray_count as f32);

        for depth in 0..reflectance_depth {
            // println!("D: {}", depth);

            new_irs.clear();
            old_irs.keys().for_each(|k| {
                new_irs.insert(*k, vec![0.0; 48_000 * 5]);
            });

            // let round_amplitude = old_irs
            //     .get(&HashableVector3::from(*self.keys_sorted.last().unwrap()))
            //     .unwrap()
            //     .iter()
            //     .max_by(|a, b| a.partial_cmp(&b).unwrap())
            //     .unwrap();
            // println!("max amplitude: {}", round_amplitude);

            new_irs
                .iter_mut()
                .collect::<Vec<_>>()
                .into_par_iter()
                .for_each(|(my_cascade_point, my_ir)| {
                    let normal = self.normals.get(my_cascade_point).unwrap();

                    let fhs = FibonacciHemisphere::new(ray_count as u64, *normal);

                    for direction in fhs {
                        let origin: Vector3 = (*my_cascade_point).into();

                        let mut in_ray = Ray::new_inf(origin + direction * 0.001, direction);

                        let ray_hit = traverse_accelerator(&uspace, &mut in_ray);

                        if ray_hit.t == f32::INFINITY {
                            // println!("{:#?}", in_ray);
                            continue;
                        };

                        let hit_position = in_ray.origin + in_ray.direction * ray_hit.t;
                        let ray_hit_triangle = &uspace.mesh.faces[mesh_accelerator.primitive_indices
                            [ray_hit.primitive_id as usize]
                            as usize];

                        let closest_cascade_point = old_irs.keys().min_by(|a, b| {
                            let da = a.distance(hit_position);
                            let db = b.distance(hit_position);
                            da.partial_cmp(&db).unwrap()
                        });

                        if closest_cascade_point.is_none() {
                            // println!("// CLOSEST CASCADE POINT IS NONE!         |||");
                            continue;
                        }

                        let closest_cascade_point = closest_cascade_point.unwrap();

                        if closest_cascade_point
                            .distance((*my_cascade_point).into())
                            .abs()
                            < 0.001
                            && ray_hit.t < 0.01
                        {
                            // println!("CLOSEST CASCADE POINT IS ME! - {}", ray_hit.t);
                            // // println!("CL  OSEST CASCADE POINT IS ME!");
                            // continue;
                        }

                        let other_ir = old_irs.get(closest_cascade_point).unwrap();

                        let offset = ((ray_hit.t as f32 / SPEED_OF_SOUND) * SAMPLE_RATE) as isize;

                        // println!("OFFSET IN SAMPLES - {}", offset);

                        let mut normal = ray_hit_triangle.normal;
                        if direction.dot(normal) > 0.0 {
                            normal = -normal; // Flip to oppose incoming ray
                        }

                        let mat_ac = F::get_material_ac(
                            &uspace.mesh.materials[ray_hit_triangle.material_index],
                        ) as f32;

                        let multiplier = F::air_absorption().powf(ray_hit.t) as f32
                            * (1.0 - mat_ac)
                            * normal.angle_between(direction).cos().abs() as f32
                            / ray_count as f32;

                        if multiplier > f32::EPSILON {
                            add_with_offset(my_ir, other_ir, offset, multiplier);
                        } else {
                            // println!("t {}", ray_hit.t);
                            // println!("air ab {}", F::air_absorption().powf(ray_hit.t));
                            // println!(
                            //     "mat ab {}",
                            //     F::get_material_ac(
                            //         &uspace.mesh.materials[ray_hit_triangle.material_index],
                            //     )
                            // );
                            // println!("lamb scat {}", normal.angle_between(direction).cos().abs());
                        }
                    }
                });

            if true {
                for (point, ir) in new_irs.iter() {
                    if let Some(final_ir) = accumulated_irs.get_mut(point) {
                        for (sample_final, sample_new) in final_ir.iter_mut().zip(ir.iter()) {
                            *sample_final += sample_new;
                        }
                    }
                }
            }

            std::mem::swap(&mut old_irs, &mut new_irs);
        }

        accumulated_irs.iter_mut().for_each(|(_, v)| {
            normalize_audio(v.as_mut_slice());
        });

        self.irs = accumulated_irs;
    }

    pub fn seed<F: SimulationFrequency>(
        &mut self,
        uspace: &USpace,
        microphone: &Microphone,
        ray_count: u32,
    ) {
        let accelerator = uspace.accelerator.as_ref().unwrap();

        let keys: Vec<HashableVector3> = self.irs.keys().cloned().collect();

        let self_handle = Arc::new(Mutex::new(&mut self.irs));

        keys.par_iter()
            .for_each_with(self_handle.clone(), |handle, p| {
                let cpoint: Vector3 = (*p).into();
                let ir: RefCell<Vec<f32>> = RefCell::new(vec![0.0; 48_000 * 3]);

                FibonacciHemisphere::new(ray_count as u64, *self.normals.get(p).unwrap())
                    .into_iter()
                    .for_each(|direction| {
                        lambert_trace::<F>(
                            uspace,
                            accelerator,
                            microphone,
                            &mut Ray::new_inf(cpoint, direction),
                            &ir,
                            1.0,
                            0.0,
                        );
                    });

                let mut ir = ir.into_inner();

                normalize_audio(&mut ir);

                let mut locked_handle = handle.lock().unwrap();
                let _ = locked_handle.insert(*p, ir);
            });
    }

    pub fn find_cascade_points(
        uspace: &mut USpace,
        microphone: Vector3,
        spatial_resolution: f32,
        reflectance_depth: u8,
        ray_count: u32,
    ) -> Vec<(Vector3, Vector3)> {
        let mesh_accelerator = if uspace.accelerator.is_some() {
            uspace.accelerator.as_ref().unwrap()
        } else {
            uspace.build_accelerator();
            uspace.accelerator.as_ref().unwrap()
        };

        let source_rays = FibonacciSphere::new(ray_count as u64);

        let local_point_buffer: Arc<ThreadLocal<RefCell<Vec<(Vector3, Vector3)>>>> =
            Arc::new(ThreadLocal::new());

        source_rays.into_par_iter().for_each_init(
            || local_point_buffer.clone(),
            |local_ir_buffer, dir: Vector3| {
                let mut ray = Ray::new_inf(microphone, dir);

                let local_buffer =
                    local_ir_buffer.get_or(|| RefCell::new(Vec::with_capacity(10_000)));

                Self::find_cascade_point_trace(
                    uspace,
                    mesh_accelerator,
                    &mut ray,
                    local_buffer,
                    reflectance_depth,
                );
            },
        );

        let point_buffers = Arc::try_unwrap(local_point_buffer).unwrap();

        // First, flatten all buffers into a single Vec
        let mut all_points: Vec<(Vector3, Vector3)> = point_buffers
            .into_iter()
            .map(|v| v.into_inner())
            .flatten()
            .collect();

        // Quick-and-dirty lexicographic sort by the first Vector3 (the point)
        all_points.sort_by(|a, b| {
            a.0.x
                .partial_cmp(&b.0.x)
                .unwrap()
                .then(a.0.y.partial_cmp(&b.0.y).unwrap())
                .then(a.0.z.partial_cmp(&b.0.z).unwrap())
        });

        let all_points: Vec<(Vector3, Vector3)> =
            all_points
                .into_iter()
                .fold(Vec::new(), |mut acc: Vec<(Vector3, Vector3)>, current| {
                    let (point, normal) = current;
                    let mut too_close = false;
                    for (existing_point, _) in &acc {
                        if point.distance(*existing_point) < spatial_resolution as f32 {
                            too_close = true;
                            break;
                        }
                    }
                    if !too_close {
                        acc.push((point, normal));
                    }
                    acc
                });

        all_points
    }

    fn find_cascade_point_trace(
        uspace: &USpace,
        mesh_accelerator: &CwBvh,
        in_ray: &mut Ray,
        local_buffer: &RefCell<Vec<(Vector3, Vector3)>>,
        depth: u8,
    ) {
        let ray_hit = traverse_accelerator(uspace, in_ray);
        if ray_hit.t == f32::INFINITY {
            // println!("ESCAPEE!");
            return;
        };

        let hit_position = in_ray.origin + in_ray.direction * ray_hit.t;
        let ray_hit_triangle = &uspace.mesh.faces
            [mesh_accelerator.primitive_indices[ray_hit.primitive_id as usize] as usize];

        {
            let mut buffer_handle = local_buffer.borrow_mut();
            buffer_handle.push((hit_position, ray_hit_triangle.normal));
        }

        if depth - 1 != 0 {
            let mut specular_ray_dir = in_ray.direction.reflect(ray_hit_triangle.normal);

            if specular_ray_dir.dot(ray_hit_triangle.normal) < 0.0 {
                specular_ray_dir *= -1.0;
            }

            Self::find_cascade_point_trace(
                uspace,
                mesh_accelerator,
                &mut Ray::new_inf(hit_position, specular_ray_dir),
                local_buffer,
                depth - 1,
            );
        }
    }
}

pub fn lambert_trace<F>(
    space: &USpace,
    mesh_accelerator: &CwBvh,
    microphone: &Microphone,
    in_ray: &Ray,
    ir_buffer: &RefCell<Vec<f32>>,
    energy: f32,
    distance_traveled: f32,
) where
    F: SimulationFrequency,
{
    if energy < 0.00001 {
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
    // Get the surface normal
    let mut normal = ray_hit_triangle.normal;

    // Ensure the normal opposes the incoming ray
    if in_ray.direction.dot(normal) > 0.0 {
        normal = -normal;
    }

    // Compute reflection once, no post-flip needed
    let specular_ray_dir = in_ray.direction.reflect(normal);

    let angle = specular_ray_dir.angle_between(normal) as f32;

    lambert_trace::<F>(
        space,
        mesh_accelerator,
        microphone,
        &mut Ray::new_inf(
            ray_hit_position + specular_ray_dir * 0.001,
            specular_ray_dir,
        ),
        ir_buffer,
        energy
            * (1.0 - ray_hit_absorption_coefficent as f32)
            * air_absorption as f32
            * angle.cos().abs() as f32,
        distance_traveled,
    );
}
