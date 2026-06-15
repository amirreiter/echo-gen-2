#![feature(portable_simd)]
#![feature(once_cell_get_mut)]
#![allow(warnings)]

mod audio;
mod cascademap;
mod accel;
mod fdn;
mod frequency;
mod microphone;
mod shared;
mod simulation;
mod uspace;
mod simulation_diffuse;

use std::time::Instant;

use rayon::{
    iter::{IntoParallelIterator, ParallelIterator},
    slice::ParallelSliceMut,
};
use simulation::generate_energy_graph;

use crate::{
    cascademap::CascadeMap,
    fdn::generate_cm_with_fdn,
    frequency::*,
    microphone::{MIC_PROFILE_4041_SP_OMNI, MIC_PROFILE_SM57, Microphone},
    shared::{
        HashableVector3, Vector3, add_with_offset, add_with_offset_kahan, normalize_audio,
        normalize_audio_64,
    },
};

fn main() {
    let uspace_file =
        std::fs::read("/Users/amirreiter/Github/project-echo/echo-gen-2/test/philharmonie3.uspace")
            .expect("USpace file not found at the specified path.");

    let mut uspace = uspace::USpace::from_buffer(&uspace_file).unwrap();
    uspace
        .mesh
        .faces
        .iter_mut()
        .for_each(|f| f.normal = f.normal.normalize());

    uspace.build_accelerator();

    // left
    let microphone_a = Microphone {
        position: Vector3::new(43.192, -33.576, 10.88),
        direction: (Vector3::new(43.939, -33.576, 10.214) - Vector3::new(43.192, -33.576, 10.88))
            .normalize(),
        profile: MIC_PROFILE_4041_SP_OMNI,
    };

    // right
    let microphone_b = Microphone {
        position: Vector3::new(43.192, -45.576, 10.88),
        direction: (Vector3::new(43.939, -45.576, 10.214) - Vector3::new(43.192, -45.576, 10.88))
            .normalize(),
        profile: MIC_PROFILE_4041_SP_OMNI,
    };

    let speaker = Vector3::new(59.705, -31.885, 3.153);

    // let start = Instant::now();
    // generate_full_energy_graph::<F_125_HZ>(&mut uspace, &microphone_a, &speaker);
    // println!("125Hz simulation took {:?}", Instant::now() - start);

    let (ir_microphone_a, ir_microphone_b) = unsafe {
        // no_denormals::no_denormals(|| {
            (
                generate_ir_from_microphone_speaker(&mut uspace, &microphone_a, &speaker),
                generate_ir_from_microphone_speaker(&mut uspace, &microphone_b, &speaker),
            )
        // })
    };

    let mut wr = hound::WavWriter::create(
        "/Users/amirreiter/Downloads/philharmonie_gen3_4041omni_ab (basic).wav",
        hound::WavSpec {
            channels: 2,
            sample_rate: 48000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        },
    )
    .unwrap();

    for (sa, sb) in ir_microphone_a.iter().zip(ir_microphone_b.iter()) {
        wr.write_sample(*sa).unwrap();
        wr.write_sample(*sb).unwrap();
    }

    wr.flush().unwrap();
}

fn generate_ir_from_microphone_speaker(
    uspace: &mut uspace::USpace,
    microphone: &Microphone,
    speaker: &Vector3,
) -> Vec<f32> {
    println!("Generating 125...");
    let (mut energy_125, peak_diffuse_125) =
        generate_full_energy_graph::<F_125_HZ>(uspace, microphone, speaker);
    println!("Generating 250...");
    let (mut energy_250, peak_diffuse_250) =
        generate_full_energy_graph::<F_250_HZ>(uspace, microphone, speaker);
    println!("Generating 500...");
    let (mut energy_500, peak_diffuse_500) =
        generate_full_energy_graph::<F_500_HZ>(uspace, microphone, speaker);
    println!("Generating 1000...");
    let (mut energy_1000, peak_diffuse_1000) =
        generate_full_energy_graph::<F_1000_HZ>(uspace, microphone, speaker);
    println!("Generating 2000...");
    let (mut energy_2000, peak_diffuse_2000) =
        generate_full_energy_graph::<F_2000_HZ>(uspace, microphone, speaker);
    println!("Generating 4000...");
    let (mut energy_4000, peak_diffuse_4000) =
        generate_full_energy_graph::<F_4000_HZ>(uspace, microphone, speaker);
    println!("Generating 8000...");
    let (mut energy_8000, peak_diffuse_8000) =
        generate_full_energy_graph::<F_8000_HZ>(uspace, microphone, speaker);
    println!("Generating 16000...");
    let (mut energy_16000, peak_diffuse_16000) =
        generate_full_energy_graph::<F_16000_HZ>(uspace, microphone, speaker);

    // Use chained iterators to find the largest sample across all bands.
    // We copy the values (from &f32 to f32) and fold with f32::max to get the peak value.
    let peak = energy_125
        .iter()
        .chain(energy_250.iter())
        .chain(energy_500.iter())
        .chain(energy_1000.iter())
        .chain(energy_2000.iter())
        .chain(energy_4000.iter())
        .chain(energy_8000.iter())
        .chain(energy_16000.iter())
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);

    // Normalize all energy bands together using the global peak (do not normalize individually)
    if peak.is_finite() && peak > 0.0 {
        let inv_peak = 1.0 / peak;
        energy_125.iter_mut().for_each(|s| *s *= inv_peak);
        energy_250.iter_mut().for_each(|s| *s *= inv_peak);
        energy_500.iter_mut().for_each(|s| *s *= inv_peak);
        energy_1000.iter_mut().for_each(|s| *s *= inv_peak);
        energy_2000.iter_mut().for_each(|s| *s *= inv_peak);
        energy_4000.iter_mut().for_each(|s| *s *= inv_peak);
        energy_8000.iter_mut().for_each(|s| *s *= inv_peak);
        energy_16000.iter_mut().for_each(|s| *s *= inv_peak);
    } else {
        panic!("Skipping normalization: peak is not positive ({})", peak);
    }

    // let start = std::time::Instant::now();
    let mut audio = audio::render_ir(
        &uspace,
        48_000 * 3,
        &energy_125,
        &energy_250,
        &energy_500,
        &energy_1000,
        &energy_2000,
        &energy_4000,
        &energy_8000,
        &energy_16000,
        peak_diffuse_125,
        peak_diffuse_250,
        peak_diffuse_500,
        peak_diffuse_1000,
        peak_diffuse_2000,
        peak_diffuse_4000,
        peak_diffuse_8000,
        peak_diffuse_16000,
    );
    // println!("Rendered audio in {:?}", std::time::Instant::now() - start);

    normalize_audio(&mut audio);

    audio
}

fn generate_full_energy_graph<F: SimulationFrequency>(
    uspace: &mut uspace::USpace,
    microphone: &Microphone,
    speaker: &Vector3,
) -> (Vec<f32>, usize) {
    const SAMPLES: u64 = 500_000;

    let mic = uspace.audio_recorder.position;

    let start = Instant::now();

    // let mut cm = cascademap::CascadeMap::new(uspace, mic, 3.0, 6, 50_000);
    // println!("---- Generating CM took: {:?}", Instant::now() - start);

    // // Increasing seed rays above 2_000 does not really affect CM echo shape.
    // let start = Instant::now();
    // cm.seed::<F>(&uspace, microphone, 2_000);
    // println!("---- Seeding CM took: {:?}", Instant::now() - start);

    // let start = Instant::now();
    // cm.bake::<F>(&uspace, 64, 16);
    // println!("---- Baking CM took: {:?}", Instant::now() - start);




    let start = Instant::now();
    let mut cm = generate_cm_with_fdn::<F>(uspace, microphone.position, 6.0, 6, 50_000);
    println!("---- Baking CM with FDN took: {:?}", Instant::now() - start);

    let start = Instant::now();
    let (mut energy, cascades) =
        generate_energy_graph::<F>(uspace, microphone, speaker, SAMPLES, Some(&cm));
    println!("---- RT took: {:?}", Instant::now() - start);

    // let start = Instant::now();
    // let (mut energy_diffuse, cascades) =
    //     simulation_diffuse::generate_energy_graph::<F>(uspace, microphone, speaker, SAMPLES * 2, None);
    // println!("---- Diffuse RT took: {:?}", Instant::now() - start);

    let start = Instant::now();
    let mut cascades: Vec<(u32, u32, f32)> = cascades
        .into_iter()
        .fold(Vec::new(), |mut acc: Vec<(u32, u32, f32)>, (a, b, val)| {
            if let Some(last) = acc.last_mut() {
                if last.0 == a && last.1 == b {
                    last.2 += val;
                    return acc;
                }
            }
            acc.push((a, b, val));
            acc
        })
        .iter()
        .filter_map(|c| {
            let mul = (c.2 as f64 / SAMPLES as f64) as f32;

            if mul < f32::EPSILON {
                Some((c.0, c.1, (c.2 as f64 / SAMPLES as f64) as f32))
            } else {
                None
            }
        })
        .collect();

    cascades.par_sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.total_cmp(&b.2))
    });

    let cascade_ir_stack: Vec<Vec<f32>> = {
        let mut ir_stack: Vec<Vec<f32>> = vec![];

        for k in cm.keys_sorted {
            let ir = cm.irs.remove(&HashableVector3::from(k)).unwrap();

            ir_stack.push(ir);
        }

        ir_stack
    };

    let mut energy_cascades: Vec<f32> = vec![0.0; energy.len()];

    accel::flatten_cascades_accel::<cubecl::wgpu::WgpuRuntime>(
        &Default::default(),
        cascades,
        cascade_ir_stack,
        energy_cascades.as_mut_slice(),
    );
    println!(
        "---- Flattening cascades (GPU) took: {:?}",
        Instant::now() - start
    );



    // {
    //     let num_threads = rayon::current_num_threads();
    //     let chunk_size = (cascades.len() + num_threads - 1) / num_threads; // Ceiling division

    //     let pstart = Instant::now();

    //     let partial_results: Vec<_> = cascades
    //         .chunks(chunk_size)
    //         .enumerate()
    //         .collect::<Vec<_>>()
    //         .into_par_iter()
    //         .map(|(chunk_idx, chunk)| {
    //             let mut local_energy_cascades: Vec<f32> = vec![0.0; energy.len()];
    //             let mut local_compensation: Vec<f32> = vec![0.0; energy.len()];

    //             let first_zero_from_right: usize = local_compensation
    //                 .iter()
    //                 .rposition(|v| *v < f32::EPSILON * 2.0)
    //                 .unwrap();

    //             chunk.iter().for_each(|(cp_index, offset, scale)| {
    //                 let cp_ir = cm
    //                     .irs
    //                     .get(&HashableVector3::from(cm.keys_sorted[*cp_index as usize]))
    //                     .unwrap();

    //                 add_with_offset_kahan(
    //                     &mut local_energy_cascades,
    //                     &cp_ir[..first_zero_from_right],
    //                     *offset as isize,
    //                     *scale / SAMPLES as f32,
    //                     &mut local_compensation,
    //                 );
    //             });

    //             (chunk_idx, local_energy_cascades)
    //         })
    //         .collect();

    //     println!("------------ A: {:?}", Instant::now() - pstart);
    //     let pstart = Instant::now();

    //     // Merge results in deterministic order
    //     let mut sorted_results = partial_results;
    //     sorted_results.sort_by_key(|(chunk_idx, _)| *chunk_idx);

    //     println!("------------ B: {:?}", Instant::now() - pstart);
    //     let pstart = Instant::now();

    //     for (_, partial_energy_cascade) in sorted_results {
    //         // Sequential reduction in deterministic order
    //         energy_cascades
    //             .iter_mut()
    //             .zip(partial_energy_cascade)
    //             .for_each(|(f, p)| *f += p);
    //     }

    //     println!("------------ C: {:?}", Instant::now() - pstart);
    // }
    // println!(
    //     "---- Flattening cascades (STD/CPU) took: {:?}",
    //     Instant::now() - start
    // );

    add_with_offset(&mut energy, &energy_cascades, 0, 1.0);

    normalize_audio(&mut energy);

    (
        energy.iter().map(|s| *s as f32).collect(),
        energy
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0,
    )
}

// use rayon::prelude::*;
// use rustfft::{Fft, FftPlanner, num_complex::Complex};
// use std::sync::Arc;
// use std::{collections::HashMap, time::Instant};

// fn compute_energy_cascades_fft_corrected(
//     cascades: &[(u32, u32, f64)],
//     output_len: usize,
//     cm: &CascadeMap,
//     samples: u64,
// ) -> Vec<f64> {
//     use rayon::prelude::*;
//     use rustfft::{FftPlanner, num_complex::Complex};
//     use std::cell::RefCell;
//     use std::collections::HashMap;

//     if cascades.is_empty() {
//         return vec![0.0; output_len];
//     }

//     // 1. Group cascades by cp_index
//     let mut groups: HashMap<u32, Vec<(u32, f64)>> = HashMap::new();
//     for &(cp_index, offset, scale) in cascades {
//         groups.entry(cp_index).or_default().push((offset, scale));
//     }

//     // 2. Find the maximum IR length
//     let max_ir_len = groups
//         .keys()
//         .filter_map(|&cp_index| {
//             if (cp_index as usize) >= cm.keys_sorted.len() {
//                 return None;
//             }
//             let key = HashableVector3::from(cm.keys_sorted[cp_index as usize]);
//             cm.irs.get(&key).map(|ir| ir.len())
//         })
//         .max()
//         .unwrap_or(1);

//     // 3. Calculate FFT size - this is critical for linear convolution
//     // We need at least output_len + max_ir_len - 1 to avoid circular convolution artifacts
//     let min_fft_len = output_len + max_ir_len - 1;
//     let n_fft = min_fft_len.next_power_of_two();

//     // 4. Process each cascade point group in parallel
//     let total_result = groups
//         .into_par_iter()
//         .map_with(
//             || {
//                 // Thread-local FFT planners and buffers
//                 let mut planner = FftPlanner::<f64>::new();
//                 let fft = planner.plan_fft_forward(n_fft);
//                 let ifft = planner.plan_fft_inverse(n_fft);

//                 let scratch_len = fft
//                     .get_inplace_scratch_len()
//                     .max(ifft.get_inplace_scratch_len());

//                 (
//                     fft,
//                     ifft,
//                     RefCell::new(vec![Complex::new(0.0, 0.0); n_fft]), // spike_fft
//                     RefCell::new(vec![Complex::new(0.0, 0.0); n_fft]), // ir_fft
//                     RefCell::new(vec![Complex::new(0.0, 0.0); scratch_len]), // scratch
//                 )
//             },
//             |thread_state, (cp_index, events)| {
//                 let (fft, ifft, spike_fft_cell, ir_fft_cell, scratch_cell) = thread_state();

//                 // Validate cp_index and get IR
//                 if (cp_index as usize) >= cm.keys_sorted.len() {
//                     return vec![0.0; output_len];
//                 }

//                 let key = HashableVector3::from(cm.keys_sorted[cp_index as usize]);
//                 let ir = match cm.irs.get(&key) {
//                     Some(ir) if !ir.is_empty() => ir,
//                     _ => return vec![0.0; output_len],
//                 };

//                 // Get mutable access to buffers
//                 let mut spike_fft = spike_fft_cell.borrow_mut();
//                 let mut ir_fft = ir_fft_cell.borrow_mut();
//                 let mut scratch = scratch_cell.borrow_mut();

//                 // Clear the buffers
//                 spike_fft.fill(Complex::new(0.0, 0.0));
//                 ir_fft.fill(Complex::new(0.0, 0.0));

//                 // Build spike train in time domain
//                 for &(offset, scale) in &events {
//                     if (offset as usize) < n_fft {
//                         spike_fft[offset as usize] += Complex::new(scale / samples as f64, 0.0);
//                     }
//                 }

//                 // Copy IR to frequency domain buffer (in time domain initially)
//                 for (i, &ir_val) in ir.iter().enumerate() {
//                     if i < n_fft {
//                         ir_fft[i] = Complex::new(ir_val, 0.0);
//                     }
//                 }

//                 // Transform both to frequency domain
//                 fft.process_with_scratch(&mut spike_fft, &mut scratch);
//                 fft.process_with_scratch(&mut ir_fft, &mut scratch);

//                 // Pointwise multiplication (convolution in frequency domain)
//                 for i in 0..n_fft {
//                     spike_fft[i] *= ir_fft[i];
//                 }

//                 // Transform back to time domain
//                 ifft.process_with_scratch(&mut spike_fft, &mut scratch);

//                 // Extract real part, normalize by FFT size, and truncate to output length
//                 let mut result = vec![0.0; output_len];
//                 let normalization = n_fft as f64;

//                 for i in 0..output_len {
//                     result[i] = spike_fft[i].re / normalization;
//                 }

//                 result
//             },
//         )
//         // 5. Sum all the results
//         .reduce(
//             || vec![0.0; output_len],
//             |mut acc, current| {
//                 for i in 0..output_len {
//                     acc[i] += current[i];
//                 }
//                 acc
//             },
//         );

//     total_result
// }
