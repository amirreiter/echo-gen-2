use std::{arch::asm, hint::black_box};

use divan::{self, Bencher, bench};

fn main() {
    divan::main();
}

#[bench]
fn initial(bencher: Bencher) {
    let offset: isize = 29_241;
    let scale: f32 = 0.443;

    bencher
        .with_inputs(|| (vec![0.21f32; 48_000 * 1000], vec![0.51f32; 48_000 * 1000]))
        .bench_values(|(mut a, b)| {
            black_box({
                add_with_offset(&mut a, &b, offset, scale);
            });
        });
}

#[bench]
fn optimized(bencher: Bencher) {
    let offset: isize = 29_241;
    let scale: f32 = 0.443;

    bencher
        .with_inputs(|| (vec![0.21f32; 48_000 * 1000], vec![0.51f32; 48_000 * 1000]))
        .bench_values(|(mut a, b)| {
            black_box({
                add_with_offset_optimized(&mut a, &b, offset, scale);
            });
        });
}

#[bench]
fn optimized_unsafe(bencher: Bencher) {
    let offset: isize = 29_241;
    let scale: f32 = 0.443;

    bencher
        .with_inputs(|| (vec![0.21f32; 48_000 * 1000], vec![0.51f32; 48_000 * 1000]))
        .bench_values(|(mut a, b)| {
            black_box({
                add_with_offset_optimized_unsafe(&mut a, &b, offset, scale);
            });
        });
}

#[bench]
fn optimized_extreme(bencher: Bencher) {
    let offset: isize = 29_241;
    let scale: f32 = 0.443;

    bencher
        .with_inputs(|| (vec![0.21f32; 48_000 * 1000], vec![0.51f32; 48_000 * 1000]))
        .bench_values(|(mut a, b)| {
            black_box({
                add_with_offset_extreme(&mut a, &b, offset, scale);
            });
        });
}

#[bench]
fn optimized_aligned(bencher: Bencher) {
    let offset: isize = 29_241;
    let scale: f32 = 0.443;

    bencher
        .with_inputs(|| (vec![0.21f32; 48_000 * 1000], vec![0.51f32; 48_000 * 1000]))
        .bench_values(|(mut a, b)| {
            black_box({
                add_with_offset_aligned(&mut a, &b, offset, scale);
            });
        });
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

pub fn add_with_offset_optimized(a: &mut [f32], b: &[f32], offset: isize, scale: f32) {
    // 1. Calculate safe bounds
    let (start_a, start_b) = if offset < 0 {
        (0usize, (-offset) as usize)
    } else {
        (offset as usize, 0usize)
    };

    if start_a >= a.len() || start_b >= b.len() {
        return;
    }

    let max_len = (a.len() - start_a).min(b.len() - start_b);

    // 2. Sub-slice to eliminate bounds checks in the loop
    let target = &mut a[start_a..start_a + max_len];
    let source = &b[start_b..start_b + max_len];

    // 3. Use Zip and iterators for autovectorization
    for (src, dst) in source.iter().zip(target.iter_mut()) {
        *dst = src.mul_add(scale, *dst);
    }
}

pub fn add_with_offset_optimized_unsafe(a: &mut [f32], b: &[f32], offset: isize, scale: f32) {
    // 1. Calculate safe bounds
    let (start_a, start_b) = if offset < 0 {
        (0usize, (-offset) as usize)
    } else {
        (offset as usize, 0usize)
    };

    if start_a >= a.len() || start_b >= b.len() {
        return;
    }

    let max_len = (a.len() - start_a).min(b.len() - start_b);
    let mut len = max_len;

    // Pointers to the start of the valid overlapping range
    let mut ptr_a = unsafe { a.as_mut_ptr().add(start_a) };
    let mut ptr_b = unsafe { b.as_ptr().add(start_b) };

    unsafe {
        while len >= 16 {
            asm!(
                // 1. Load B data (Source)
                "ldp {q1:q}, {q2:q}, [{ptr_b}]",
                "ldp {q3:q}, {q4:q}, [{ptr_b}, #32]",

                // 2. Load A data (Destination)
                "ldp {q5:q}, {q6:q}, [{ptr_a}]",
                "ldp {q7:q}, {q8:q}, [{ptr_a}, #32]",

                // 3. Fused Multiply-Add
                // We use {v_scale:v}.s[0] to tell ARM to use the first lane of the register
                "fmla {q5}.4s, {q1}.4s, {v_scale:v}.s[0]",
                "fmla {q6}.4s, {q2}.4s, {v_scale:v}.s[0]",
                "fmla {q7}.4s, {q3}.4s, {v_scale:v}.s[0]",
                "fmla {q8}.4s, {q4}.4s, {v_scale:v}.s[0]",

                // 4. Store A data back
                "stp {q5:q}, {q6:q}, [{ptr_a}]",
                "stp {q7:q}, {q8:q}, [{ptr_a}, #32]",

                // 5. Update pointers
                "add {ptr_a}, {ptr_a}, #64",
                "add {ptr_b}, {ptr_b}, #64",

                ptr_a = inout(reg) ptr_a,
                ptr_b = inout(reg) ptr_b,
                v_scale = in(vreg) scale,
                q1 = out(vreg) _, q2 = out(vreg) _,
                q3 = out(vreg) _, q4 = out(vreg) _,
                q5 = out(vreg) _, q6 = out(vreg) _,
                q7 = out(vreg) _, q8 = out(vreg) _,
                options(nostack)
            );
            len -= 16;
        }

        // Tail: Handle remaining 0-15 elements
        for i in 0..len {
            let src_val = *ptr_b.add(i);
            let dst_val = *ptr_a.add(i);
            *ptr_a.add(i) = src_val.mul_add(scale, dst_val);
        }
    }
}


pub fn add_with_offset_extreme(a: &mut [f32], b: &[f32], offset: isize, scale: f32) {
    let (start_a, start_b) = if offset < 0 {
        (0usize, (-offset) as usize)
    } else {
        (offset as usize, 0usize)
    };

    if start_a >= a.len() || start_b >= b.len() {
        return;
    }

    let max_len = (a.len() - start_a).min(b.len() - start_b);
    let mut len = max_len;
    let mut ptr_a = unsafe { a.as_mut_ptr().add(start_a) };
    let mut ptr_b = unsafe { b.as_ptr().add(start_b) };

    unsafe {
        while len >= 16 {
            asm!(
                // 1. Prefetch data for the NEXT iteration (64 bytes ahead)
                "prfm pldl1keep, [{ptr_b}, #128]",
                "prfm pldl1keep, [{ptr_a}, #128]",

                // 2. Interleaved Load and Math Block 1
                "ldp {q1:q}, {q2:q}, [{ptr_b}]",      // Load B[0..7]
                "ldp {q5:q}, {q6:q}, [{ptr_a}]",      // Load A[0..7]
                "fmla {q5}.4s, {q1}.4s, {v_scale:v}.s[0]",
                "fmla {q6}.4s, {q2}.4s, {v_scale:v}.s[0]",
                "stp {q5:q}, {q6:q}, [{ptr_a}]",      // Store A[0..7]

                // 3. Interleaved Load and Math Block 2
                "ldp {q3:q}, {q4:q}, [{ptr_b}, #32]", // Load B[8..15]
                "ldp {q7:q}, {q8:q}, [{ptr_a}, #32]", // Load A[8..15]
                "fmla {q7}.4s, {q3}.4s, {v_scale:v}.s[0]",
                "fmla {q8}.4s, {q4}.4s, {v_scale:v}.s[0]",
                "stp {q7:q}, {q8:q}, [{ptr_a}, #32]", // Store A[8..15]

                // 4. Update pointers
                "add {ptr_a}, {ptr_a}, #64",
                "add {ptr_b}, {ptr_b}, #64",

                ptr_a = inout(reg) ptr_a,
                ptr_b = inout(reg) ptr_b,
                v_scale = in(vreg) scale,
                q1 = out(vreg) _, q2 = out(vreg) _,
                q3 = out(vreg) _, q4 = out(vreg) _,
                q5 = out(vreg) _, q6 = out(vreg) _,
                q7 = out(vreg) _, q8 = out(vreg) _,
                options(nostack)
            );
            len -= 16;
        }

        // Standard Rust tail for remainder
        for i in 0..len {
            *ptr_a.add(i) = (*ptr_b.add(i)).mul_add(scale, *ptr_a.add(i));
        }
    }
}

pub fn add_with_offset_aligned(a: &mut [f32], b: &[f32], offset: isize, scale: f32) {
    // 1. Calculate the valid overlapping range
    let (start_a, start_b) = if offset < 0 {
        (0usize, (-offset) as usize)
    } else {
        (offset as usize, 0usize)
    };

    if start_a >= a.len() || start_b >= b.len() {
        return;
    }

    let max_len = (a.len() - start_a).min(b.len() - start_b);
    let mut target = &mut a[start_a..start_a + max_len];
    let mut source = &b[start_b..start_b + max_len];

    // 2. Alignment Preamble
    // Align 'target' to 32-byte boundary (8 floats)
    let ptr_addr = target.as_ptr() as usize;
    let alignment_offset = (32 - (ptr_addr % 32)) % 32 / 4; // Elements needed to reach 32-byte alignment
    let preamble_len = alignment_offset.min(target.len());

    if preamble_len > 0 {
        let (t_pre, t_rem) = target.split_at_mut(preamble_len);
        let (s_pre, s_rem) = source.split_at(preamble_len);

        for (dst, src) in t_pre.iter_mut().zip(s_pre.iter()) {
            *dst = src.mul_add(scale, *dst);
        }
        target = t_rem;
        source = s_rem;
    }

    // 3. Main Vectorized Loop
    // Processing in chunks of 16 allows the compiler to use 4 NEON registers
    let mut t_chunks = target.chunks_exact_mut(16);
    let mut s_chunks = source.chunks_exact(16);

    for (t_chunk, s_chunk) in t_chunks.by_ref().zip(s_chunks.by_ref()) {
        // This pattern is easily recognized for FMLA vectorization
        for i in 0..16 {
            t_chunk[i] = s_chunk[i].mul_add(scale, t_chunk[i]);
        }
    }

    // 4. Final Tail
    let t_rem = t_chunks.into_remainder();
    let s_rem = s_chunks.remainder();
    for (dst, src) in t_rem.iter_mut().zip(s_rem.iter()) {
        *dst = src.mul_add(scale, *dst);
    }
}
