use std::{io::Read, time::Duration};

use anyhow::Result;
use flate2::read::GzDecoder;
use obvhs::{Boundable, BvhBuildParams, aabb::Aabb, cwbvh::builder::build_cwbvh};
use serde::{Deserialize, Serialize};

use crate::shared::Vector3;

#[derive(Serialize, Deserialize, Debug)]
pub struct MeshTriangle {
    pub vertices: [Vector3; 3],
    pub normal: Vector3,
    pub material_index: usize,
}

impl MeshTriangle {
    #[inline(always)]
    pub fn ray_collision_check(&self, origin: &Vector3, direction: &Vector3) -> Option<f32> {
        let e1 = self.vertices[1] - self.vertices[0];
        let e2 = self.vertices[2] - self.vertices[0];

        let ray_cross_e2 = direction.cross(e2);
        let det = e1.dot(ray_cross_e2);

        // Enable backface collisions
        if det.abs() < f32::EPSILON {
            return None;
        }

        let inv_det = 1.0 / det;
        let s = origin - self.vertices[0];
        let u = inv_det * s.dot(ray_cross_e2);
        if u < 0.0 || u > 1.0 {
            return None;
        }

        let s_cross_e1 = s.cross(e1);
        let v = inv_det * direction.dot(s_cross_e1);
        if v < 0.0 || u + v > 1.0 {
            return None;
        }

        // At this stage we can compute t to find out where the intersection point is on the line.
        let t = inv_det * e2.dot(s_cross_e1);

        if t > f32::EPSILON {
            // Successful ray intersection.
            return Some(t);
        } else {
            // This means that there is a line intersection but not a ray intersection.
            return None;
        }
    }

    #[inline(always)]
    pub fn surface_area(&self) -> f32 {
        let e1 = self.vertices[1] - self.vertices[0];
        let e2 = self.vertices[2] - self.vertices[0];

        0.5 * e1.cross(e2).length()
    }
}

const EPSILON: f32 = 1e-3;

impl Boundable for MeshTriangle {
    fn aabb(&self) -> Aabb {
        let mut min = self.vertices[0];
        let mut max = self.vertices[0];

        for vertex in &self.vertices {
            min.x = min.x.min(vertex.x);
            min.y = min.y.min(vertex.y);
            min.z = min.z.min(vertex.z);

            max.x = max.x.max(vertex.x);
            max.y = max.y.max(vertex.y);
            max.z = max.z.max(vertex.z);
        }

        Aabb {
            min: min - Vector3::splat(EPSILON),
            max: max + Vector3::splat(EPSILON),
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
pub struct SurfaceMaterial {
    pub ac_125hz: f32,
    pub ac_250hz: f32,
    pub ac_500hz: f32,
    pub ac_1000hz: f32,
    pub ac_2000hz: f32,
    pub ac_4000hz: f32,
}

#[derive(Serialize, Deserialize)]
pub struct Mesh {
    pub materials: Vec<SurfaceMaterial>,
    pub faces: Vec<MeshTriangle>,
    pub volume: f32,
}

#[derive(Serialize, Deserialize)]
pub struct AudioEmitter {
    pub position: Vector3,
    pub rotation: Vector3,
}

#[derive(Serialize, Deserialize)]
pub struct AudioRecorder {
    pub position: Vector3,
    pub rotation: Vector3,
}

#[derive(Serialize, Deserialize)]
pub struct USpace {
    pub mesh: Mesh,
    pub audio_emitter: AudioEmitter,
    pub audio_recorder: AudioRecorder,
    #[serde(skip)]
    pub accelerator: Option<obvhs::cwbvh::CwBvh>,
}

impl USpace {
    pub fn from_buffer(buffer: &[u8]) -> Result<Self> {
        let mut gz_decoder: GzDecoder<&[u8]> = GzDecoder::new(buffer);
        let mut uspace_binary_buf: Vec<u8> = Vec::new();

        gz_decoder.read_to_end(&mut uspace_binary_buf)?;

        let uspace_string_buf: &str = std::str::from_utf8(&uspace_binary_buf)?;
        let uspace: USpace = serde_json::from_str(uspace_string_buf)?;

        return Ok(uspace);
    }

    pub fn build_accelerator(&mut self) {
        self.accelerator = Some(build_cwbvh(
            &self.mesh.faces,
            BvhBuildParams::very_slow_build(),
            &mut Duration::ZERO,
        ));
    }
}
