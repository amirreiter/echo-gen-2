use fundsp::{hacker::AudioNode, hacker32 as dsp};
use rand::{self, Rng};

use crate::frequency::*;
use crate::shared::PoissonRateRampIterator;
use crate::{frequency::SimulationFrequency, uspace::USpace};

const E: f32 = 2.71828182846;

fn timeweight(sample: f32, time: f32, rt60: f32, start: f32) -> f32 {
    sample * E.powf((time - start) * (0.001f32.ln() / rt60))
}

fn eyring_rt60<F: SimulationFrequency>(uspace: &USpace) -> f32 {
    let num_faces = uspace.mesh.faces.len();

    let sa: f32 = uspace.mesh.faces.iter().map(|f| f.surface_area()).sum();
    let a: f32 = uspace
        .mesh
        .faces
        .iter()
        .map(|f| F::get_material_ac(&uspace.mesh.materials[f.material_index]))
        .sum::<f32>()
        / num_faces as f32;
    (0.161 * uspace.mesh.volume.abs()) / (-sa * (1.0 - a).ln())
}

pub fn render_ir(
    uspace: &USpace,
    render_samples: usize,
    energy_125: &[f32],
    energy_250: &[f32],
    energy_500: &[f32],
    energy_1000: &[f32],
    energy_2000: &[f32],
    energy_4000: &[f32],
    energy_8000: &[f32],
    energy_16000: &[f32],
    begin_stat_decay_125: usize,
    begin_stat_decay_250: usize,
    begin_stat_decay_500: usize,
    begin_stat_decay_1000: usize,
    begin_stat_decay_2000: usize,
    begin_stat_decay_4000: usize,
    begin_stat_decay_8000: usize,
    begin_stat_decay_16000: usize,
) -> Vec<f32> {
    const SAMPLE_RATE: f64 = 48_000.0;

    fn sample_to_seconds(s: usize) -> f32 {
        (s as f64 / SAMPLE_RATE) as f32
    }

    // Create frequency specific poisson generators

    let rt60_125 = eyring_rt60::<F_125_HZ>(&uspace);
    let rt60_250 = eyring_rt60::<F_250_HZ>(&uspace);
    let rt60_500 = eyring_rt60::<F_500_HZ>(&uspace);
    let rt60_1000 = eyring_rt60::<F_1000_HZ>(&uspace);
    let rt60_2000 = eyring_rt60::<F_2000_HZ>(&uspace);
    let rt60_4000 = eyring_rt60::<F_4000_HZ>(&uspace);
    let rt60_8000 = eyring_rt60::<F_8000_HZ>(&uspace);
    let rt60_16000 = eyring_rt60::<F_16000_HZ>(&uspace);

    println!("Room 125 RT60: {}", rt60_125);
    println!("Room 16000 RT60: {}", rt60_16000);

    let mut poisson_125 = PoissonRateRampIterator::new(
        begin_stat_decay_125,
        (rt60_125 * SAMPLE_RATE as f32) as usize,
        0.5,
        None,
    );
    let mut poisson_250 = PoissonRateRampIterator::new(
        begin_stat_decay_250,
        (rt60_250 * SAMPLE_RATE as f32) as usize,
        0.5,
        None,
    );
    let mut poisson_500 = PoissonRateRampIterator::new(
        begin_stat_decay_500,
        (rt60_500 * SAMPLE_RATE as f32) as usize,
        0.5,
        None,
    );
    let mut poisson_1000 = PoissonRateRampIterator::new(
        begin_stat_decay_1000,
        (rt60_1000 * SAMPLE_RATE as f32) as usize,
        0.5,
        None,
    );
    let mut poisson_2000 = PoissonRateRampIterator::new(
        begin_stat_decay_2000,
        (rt60_2000 * SAMPLE_RATE as f32) as usize,
        0.5,
        None,
    );
    let mut poisson_4000 = PoissonRateRampIterator::new(
        begin_stat_decay_4000,
        (rt60_4000 * SAMPLE_RATE as f32) as usize,
        0.25,
        None,
    );
    let mut poisson_8000 = PoissonRateRampIterator::new(
        begin_stat_decay_8000,
        (rt60_8000 * SAMPLE_RATE as f32) as usize,
        0.1,
        None,
    );
    let mut poisson_16000 = PoissonRateRampIterator::new(
        begin_stat_decay_16000,
        (rt60_16000 * SAMPLE_RATE as f32) as usize,
        0.01,
        None,
    );

    let mut white_noise: Vec<f32> = vec![0.0; render_samples];

    let rng: rand::rngs::StdRng = rand::SeedableRng::seed_from_u64(12345);

    let uniform =
        rand::distr::Uniform::new_inclusive(-1.0, 1.0).expect("Failed to generate white noise.");
    white_noise
        .iter_mut()
        .zip(rng.sample_iter(uniform))
        // Populate the result with white noise.
        .for_each(|(v, n)| *v = n);

    let mut filter_125 = dsp::bandpass_hz(125.0, 1.414);
    let mut filter_250 = dsp::bandpass_hz(250.0, 1.414);
    let mut filter_500 = dsp::bandpass_hz(500.0, 1.414);
    let mut filter_1000 = dsp::bandpass_hz(1000.0, 1.414);
    let mut filter_2000 = dsp::bandpass_hz(2000.0, 1.414);
    let mut filter_4000 = dsp::bandpass_hz(4000.0, 1.414);
    let mut filter_8000 = dsp::bandpass_hz(8000.0, 1.414);
    let mut filter_16000 = dsp::bandpass_hz(16000.0, 1.414);

    let mut filter_20000 = dsp::lowpass_hz(24000.0, 0.5);

    filter_125.set_sample_rate(SAMPLE_RATE);
    filter_250.set_sample_rate(SAMPLE_RATE);
    filter_500.set_sample_rate(SAMPLE_RATE);
    filter_1000.set_sample_rate(SAMPLE_RATE);
    filter_2000.set_sample_rate(SAMPLE_RATE);
    filter_4000.set_sample_rate(SAMPLE_RATE);
    filter_8000.set_sample_rate(SAMPLE_RATE);
    filter_16000.set_sample_rate(SAMPLE_RATE);

    filter_20000.set_sample_rate(SAMPLE_RATE);

    filter_125.allocate();
    filter_250.allocate();
    filter_500.allocate();
    filter_1000.allocate();
    filter_2000.allocate();
    filter_4000.allocate();
    filter_8000.allocate();
    filter_16000.allocate();

    filter_20000.allocate();

    let mut result: Vec<f32> = vec![0.0; render_samples];

    // result.iter_mut().for_each(|s| *s = poisson_125.next().unwrap_or(0.5) as f32);

    // result
    //     .iter_mut()
    //     .zip(white_noise)
    //     .enumerate()
    //     .for_each(|(i, (v, n))| {
    //         *v = filter_20000.filter_mono(
    //             filter_125.filter_mono(n * (timeweight(poisson_125.next().unwrap_or(0.0) as f32, i as f32 / sample_rate as f32, rt60_125, seconds_to_loudest_noise)))
    //             + filter_250.filter_mono(n * (timeweight(poisson_250.next().unwrap_or(0.0) as f32, i as f32 / sample_rate as f32, rt60_250, seconds_to_loudest_noise)))
    //             + filter_500.filter_mono(n * (timeweight(poisson_500.next().unwrap_or(0.0) as f32, i as f32 / sample_rate as f32, rt60_500, seconds_to_loudest_noise)))
    //             + filter_1000.filter_mono(n * (timeweight(poisson_1000.next().unwrap_or(0.0) as f32, i as f32 / sample_rate as f32, rt60_1000, seconds_to_loudest_noise)))
    //             + filter_2000.filter_mono(n * (timeweight(poisson_2000.next().unwrap_or(0.0) as f32, i as f32 / sample_rate as f32, rt60_2000, seconds_to_loudest_noise)))
    //             + filter_4000.filter_mono(n * (timeweight(poisson_4000.next().unwrap_or(0.0) as f32, i as f32 / sample_rate as f32, rt60_4000, seconds_to_loudest_noise)))
    //             + filter_8000.filter_mono(n * (timeweight(poisson_8000.next().unwrap_or(0.0) as f32, i as f32 / sample_rate as f32, rt60_8000, seconds_to_loudest_noise)))
    //             + filter_16000.filter_mono(n * (timeweight(poisson_16000.next().unwrap_or(0.0) as f32, i as f32 / sample_rate as f32, rt60_16000, seconds_to_loudest_noise)))
    //         );
    //     });

    // Statistical echo is never louder than the latest loudest peak

    result
        .iter_mut()
        .zip(&mut white_noise)
        .enumerate()
        .for_each(|(i, (v, n))| {
            let t = i as f32 / SAMPLE_RATE as f32;
            let mut sample = 0.0;

            // 125 Hz band
            // let poisson_component = 1.0
            //     * timeweight(
            //         poisson_125.next().unwrap_or(0.0) as f32,
            //         t,
            //         rt60_125,
            //         sample_to_seconds(begin_stat_decay_125),
            //     );
            // sample += filter_125.filter_mono(*n * (energy_125[i] + poisson_component));
            sample += filter_125.filter_mono(*n * (energy_125[i]));

            // 250 Hz band
            // let poisson_component = 1.0
            //     * timeweight(
            //         poisson_250.next().unwrap_or(0.0) as f32,
            //         t,
            //         rt60_250,
            //         sample_to_seconds(begin_stat_decay_250),
            //     );
            // sample += filter_250.filter_mono(*n * (energy_250[i] + poisson_component));
            sample += filter_250.filter_mono(*n * (energy_250[i]));

            // 500 Hz band
            // let poisson_component = 1.0
            //     * timeweight(
            //         poisson_500.next().unwrap_or(0.0) as f32,
            //         t,
            //         rt60_500,
            //         sample_to_seconds(begin_stat_decay_500),
            //     );
            // sample += filter_500.filter_mono(*n * (energy_500[i] + poisson_component));
            sample += filter_500.filter_mono(*n * (energy_500[i]));

            // 1 kHz band
            // let poisson_component = 1.0
            //     * timeweight(
            //         poisson_1000.next().unwrap_or(0.0) as f32,
            //         t,
            //         rt60_1000,
            //         sample_to_seconds(begin_stat_decay_1000),
            //     );
            // sample += filter_1000.filter_mono(*n * (energy_1000[i] + poisson_component));
            sample += filter_1000.filter_mono(*n * (energy_1000[i]));

            // 2 kHz band
            // let poisson_component = 1.0
            //     * timeweight(
            //         poisson_2000.next().unwrap_or(0.0) as f32,
            //         t,
            //         rt60_2000,
            //         sample_to_seconds(begin_stat_decay_2000),
            //     );
            // sample += filter_2000.filter_mono(*n * (energy_2000[i] + poisson_component));
            sample += filter_2000.filter_mono(*n * (energy_2000[i]));

            // 4 kHz band
            // let poisson_component = 1.0
            //     * timeweight(
            //         poisson_4000.next().unwrap_or(0.0) as f32,
            //         t,
            //         rt60_4000,
            //         sample_to_seconds(begin_stat_decay_4000),
            //     );
            // sample += filter_4000.filter_mono(*n * (energy_4000[i] + poisson_component));
            sample += filter_4000.filter_mono(*n * (energy_4000[i]));

            // 8 kHz band
            // let poisson_component = 0.333
            //     * timeweight(
            //         poisson_8000.next().unwrap_or(0.0) as f32,
            //         t,
            //         rt60_8000,
            //         sample_to_seconds(begin_stat_decay_8000),
            //     );
            // sample += filter_8000.filter_mono(*n * (energy_8000[i] + poisson_component));
            sample += filter_8000.filter_mono(*n * (energy_8000[i]));

            // 16 kHz band
            // let poisson_component = 0.05
            //     * timeweight(
            //         poisson_16000.next().unwrap_or(0.0) as f32,
            //         t,
            //         rt60_16000,
            //         sample_to_seconds(begin_stat_decay_16000),
            //     );
            // sample += filter_16000.filter_mono(*n * (energy_16000[i] + poisson_component));
            sample += filter_16000.filter_mono(*n * (energy_16000[i]));

            *v += filter_20000.filter_mono(sample);
        });

    result
}
