use core::f64;
use hashbrown::HashMap;
use rand::distr::Uniform;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::cell::{OnceCell, RefCell};
use std::hash::{Hash, Hasher};
use std::sync::OnceLock;

use glam;

pub fn db_to_amplitude(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}

// The vector type for the project:
// f32 triple with SIMD support.
pub type Vector3 = glam::Vec3A;

// A hashable variant of Vector3, accurate to 3 decimal places
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct HashableVector3(Vector3);

impl From<Vector3> for HashableVector3 {
    fn from(v: Vector3) -> Self {
        HashableVector3(v)
    }
}

impl From<HashableVector3> for Vector3 {
    fn from(hv: HashableVector3) -> Self {
        hv.0
    }
}

impl std::ops::Deref for HashableVector3 {
    type Target = Vector3;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Hash for HashableVector3 {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let x_rounded = (self.0.x * 1000.0).round() as u32;
        let y_rounded = (self.0.y * 1000.0).round() as u32;
        let z_rounded = (self.0.z * 1000.0).round() as u32;

        x_rounded.hash(state);
        y_rounded.hash(state);
        z_rounded.hash(state);
    }
}

impl Eq for HashableVector3 {}

impl PartialEq for HashableVector3 {
    fn eq(&self, other: &Self) -> bool {
        let x_rounded = (self.0.x * 1000.0).round() as u32;
        let y_rounded = (self.0.y * 1000.0).round() as u32;
        let z_rounded = (self.0.z * 1000.0).round() as u32;

        let other_x_rounded = (other.0.x * 1000.0).round() as u32;
        let other_y_rounded = (other.0.y * 1000.0).round() as u32;
        let other_z_rounded = (other.0.z * 1000.0).round() as u32;

        x_rounded == other_x_rounded && y_rounded == other_y_rounded && z_rounded == other_z_rounded
    }
}

const PHI_RAD: f32 = 2.39996322972865332;

pub struct FibonacciSphere {
    index: u64,

    samples: u64,
}

impl FibonacciSphere {
    pub fn new(samples: u64) -> FibonacciSphere {
        FibonacciSphere { index: 0, samples }
    }

    pub fn into_par_iter(self) -> impl ParallelIterator<Item = Vector3> {
        (0..self.samples).into_par_iter().map(move |index| {
            let y = 1.0 - (index as f64 / (self.samples - 1) as f64) * 2.0;

            let radius = f64::sqrt(1.0 - y * y);

            let theta = 1.618033988749895 * index as f64;

            let x = f64::cos(theta) * radius;
            let z = f64::sin(theta) * radius;

            Vector3::new(x as f32, y as f32, z as f32).normalize()
        })
    }
}

impl Iterator for FibonacciSphere {
    type Item = Vector3;

    fn next(&mut self) -> Option<Vector3> {
        if self.index >= self.samples {
            return None;
        }

        let y = 1.0 - (self.index as f32 / (self.samples - 1) as f32) * 2.0;
        let radius = f32::sqrt(1.0 - y * y);
        let theta = PHI_RAD * self.index as f32;

        let x = f32::cos(theta) * radius;
        let z = f32::sin(theta) * radius;

        self.index += 1;

        Some(Vector3::new(x as f32, y as f32, z as f32).normalize())
    }
}

pub struct FibonacciHemisphere {
    index: u64,

    samples: u64,
    normal: Vector3,
}

impl FibonacciHemisphere {
    pub fn new(samples: u64, normal: Vector3) -> Self {
        Self {
            index: 0,
            samples,
            normal: normal.normalize(),
        }
    }

    fn sample(&self, index: u64) -> Vector3 {
        // Golden angle
        let theta = index as f32 * std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());

        // Avoid clumping at poles
        let y = 1.0 - (index as f32 + 0.5) / self.samples as f32;
        let radius = (1.0 - y * y).max(0.0).sqrt();

        let x = theta.cos() * radius;
        let z = theta.sin() * radius;

        let v3 = Vector3::new(x, y, z);

        // Orthonormal basis
        let normal_unit = self.normal;
        let tangent = if normal_unit.x.abs() > 0.9 {
            normal_unit.cross(Vector3::Z).normalize()
        } else {
            normal_unit.cross(Vector3::X).normalize()
        };
        let bitangent = normal_unit.cross(tangent).normalize();

        // Transform to oriented hemisphere
        (tangent * v3.x + bitangent * v3.z + normal_unit * v3.y).normalize()
    }

    /// Parallel version
    pub fn into_par_iter(self) -> impl ParallelIterator<Item = Vector3> {
        (0..self.samples)
            .into_par_iter()
            .map(move |i| self.sample(i))
    }
}

impl Iterator for FibonacciHemisphere {
    type Item = Vector3;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.samples {
            return None;
        }
        let v = self.sample(self.index);
        self.index += 1;
        Some(v)
    }
}

// Thread-local seeded RNG
// thread_local! {
//     static SEEDED_RNG: RefCell<StdRng> = RefCell::new(StdRng::seed_from_u64(42));
// }

// #[inline(always)]
// pub fn random_vector_from_normal(normal: &Vector3) -> Vector3 {
//     // What a horrendous function.
//     let random_vec3 = glam::Vec3A::from(
//         SEEDED_RNG.with(|rng| {
//             rng.borrow_mut().sample::<glam::Vec3, Uniform<glam::Vec3>>(
//                 Uniform::new(glam::Vec3::NEG_ONE, glam::Vec3::ONE)
//                     .expect("Could not generate random Vector3."),
//             )
//         }).to_array(),
//     );

//     let dot = random_vec3.dot(*normal);
//     if dot < 0.0 { -random_vec3 } else { random_vec3 }
// }

pub fn spherical_interpolate_triple(
    p1: Vector3,
    p2: Vector3,
    p3: Vector3,
    v1: f32,
    v2: f32,
    v3: f32,
    target: Vector3,
) -> f32 {
    // Compute the total spherical area of the triangle (using L’Huilier’s formula)
    let total_area = spherical_triangle_area(p1, p2, p3);

    // Compute the sub-areas of the spherical triangle formed by the target
    let area1 = spherical_triangle_area(target, p2, p3);
    let area2 = spherical_triangle_area(p1, target, p3);
    let area3 = spherical_triangle_area(p1, p2, target);

    // The barycentrics are just the ratio of these areas to the total area
    let w1 = area1 / total_area;
    let w2 = area2 / total_area;
    let w3 = area3 / total_area;

    // Return the interpolated value
    w1 * v1 + w2 * v2 + w3 * v3
}

/// Computes the spherical area (spherical excess) of the triangle defined by unit vectors a, b, c.
fn spherical_triangle_area(a: Vector3, b: Vector3, c: Vector3) -> f32 {
    // Ensure all vectors are normalized
    let a = a.normalize();
    let b = b.normalize();
    let c = c.normalize();

    // Compute the lengths of the sides (i.e. the angles between the points)
    let ab = (a.dot(b)).clamp(-1.0, 1.0).acos();
    let bc = (b.dot(c)).clamp(-1.0, 1.0).acos();
    let ca = (c.dot(a)).clamp(-1.0, 1.0).acos();

    // Semi-perimeter
    let s = (ab + bc + ca) / 2.0;

    // Use L'Huilier's formula:
    //   tan(E/4) = sqrt( tan(s/2) * tan((s-ab)/2) * tan((s-bc)/2) * tan((s-ca)/2) )
    let tan_s = (s / 2.0).tan();
    let tan_s_ab = ((s - ab) / 2.0).tan();
    let tan_s_bc = ((s - bc) / 2.0).tan();
    let tan_s_ca = ((s - ca) / 2.0).tan();

    let product = tan_s * tan_s_ab * tan_s_bc * tan_s_ca;
    if product < 0.0 {
        0.0
    } else {
        // Spherical excess (area on a unit sphere) is 4 * arctan(sqrt(product))
        4.0 * (product.sqrt()).atan()
    }
}

pub fn normalize_audio(audio: &mut [f32]) {
    let max_amplitude: f32 = audio
        .iter()
        .fold(0.0, |max_amp, &sample| max_amp.max(sample.abs()));

    // Normalize
    if max_amplitude > 0.0 {
        let scale = 1.0 / max_amplitude;
        audio.iter_mut().for_each(|sample| *sample *= scale);
    }
}

pub fn normalize_audio_64(audio: &mut [f64]) {
    let max_amplitude: f64 = audio
        .iter()
        .fold(0.0, |max_amp, &sample| max_amp.max(sample.abs()));

    // Normalize
    if max_amplitude > 0.0 {
        let scale = 1.0 / max_amplitude;
        audio.iter_mut().for_each(|sample| *sample *= scale);
    }
}

pub struct PoissonRateRampIterator {
    current_sample_index: usize,
    start_index: usize,
    peak_sample_index: usize, // The index (0-based) where the rate/probability is maximal.
    max_probability: f32,     // The probability of 1.0 at the peak_sample_index (must be in [0,1]).
    rng: StdRng,
}

impl PoissonRateRampIterator {
    pub fn new(
        start_index: usize,
        peak_sample_index: usize,
        max_probability: f32,
        seed: Option<u64>,
    ) -> Self {
        if !(0.0..=1.0).contains(&max_probability) {
            panic!("max_probability must be between 0.0 and 1.0, inclusive.");
        }

        let rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };

        PoissonRateRampIterator {
            current_sample_index: 0,
            start_index,
            peak_sample_index,
            max_probability,
            rng,
        }
    }
}

impl Iterator for PoissonRateRampIterator {
    type Item = f64; // Output will be either 0.0 or 1.0

    fn next(&mut self) -> Option<Self::Item> {
        if self.current_sample_index > self.peak_sample_index {
            // We have generated all samples up to and including the peak_sample_index
            return Some(1.0);
        }

        let current_probability: f32;

        if self.current_sample_index < self.start_index {
            self.current_sample_index += 1;
            return None;
        }

        if self.peak_sample_index == 0 {
            // If the peak is at the very first sample (index 0),
            // the probability is max_probability for this single sample.
            current_probability = self.max_probability;
        } else {
            // Linearly ramp the probability from 0 up to max_probability.
            // The progress is (current_sample_index / peak_sample_index).
            let progress = self.current_sample_index as f32 / self.peak_sample_index as f32;
            current_probability = self.max_probability * progress;
        }

        // Ensure probability is clamped, though it should be by construction if max_probability <= 1.0
        let current_probability = current_probability.clamp(0.0, 1.0);

        // Generate a random number and compare with the current probability
        let random_value = self.rng.random::<f32>(); // Generates a float in [0.0, 1.0)

        let output = if random_value < current_probability {
            1.0
        } else {
            0.0
        };

        self.current_sample_index += 1;
        Some(output)
    }
}

#[repr(transparent)]
pub struct SparseIR(HashMap<usize, f32>);

impl SparseIR {
    pub fn new() -> Self {
        return Self(HashMap::new());
    }

    pub fn add(&mut self, index: usize, value: f32) {
        self.0
            .insert(index, self.0.get(&index).unwrap_or(&0.0) + value);
    }

    pub fn get(&self, index: usize) -> f32 {
        *self.0.get(&index).unwrap_or(&0.0)
    }
}

/// Adds `b` into `a` with an offset and scaling factor.
///
/// - `a`: destination vector, modified in place
/// - `b`: source vector
/// - `offset`: starting index in `a` where `b[0]` should be added
/// - `scale`: multiplier applied to `b` before adding
pub fn add_with_offset(a: &mut [f32], b: &[f32], offset: isize, scale: f32) {
    let (start_a, start_b) = if offset < 0 {
        (0usize, (-offset) as usize)
    } else {
        (offset as usize, 0usize)
    };

    if start_a >= a.len() || start_b >= b.len() {
        return;
    }

    let max_len = (a.len() - start_a).min(b.len() - start_b);

    for i in 0..max_len {
        // fused multiply-add: b * scale + a
        a[start_a + i] = b[start_b + i].mul_add(scale, a[start_a + i]);
    }
}

/// Adds `b` into `a` with an offset and scaling factor using Kahan compensated summation.
///
/// - `a`: destination vector, modified in place
/// - `b`: source vector
/// - `offset`: starting index in `a` where `b[0]` should be added
/// - `scale`: multiplier applied to `b` before adding
/// - `compensation`: compensation array for Kahan summation, must be same length as `a`
pub fn add_with_offset_kahan(
    a: &mut [f32],
    b: &[f32],
    offset: isize,
    scale: f32,
    compensation: &mut [f32],
) {
    let (start_a, start_b) = if offset < 0 {
        (0usize, (-offset) as usize)
    } else {
        (offset as usize, 0usize)
    };
    if start_a >= a.len() || start_b >= b.len() {
        return;
    }
    let max_len = (a.len() - start_a).min(b.len() - start_b);

    for i in 0..max_len {
        let idx = start_a + i;
        let scaled_b = b[start_b + i] * scale;

        // Kahan compensated summation
        let y = scaled_b - compensation[idx];
        let t = a[idx] + y;
        compensation[idx] = (t - a[idx]) - y;
        a[idx] = t;
    }
}
