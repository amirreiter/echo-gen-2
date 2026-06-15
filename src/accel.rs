use cubecl::prelude::*;

pub fn flatten_cascades_accel<R: Runtime>(
    device: &R::Device,
    cascades: Vec<(u32, u32, f32)>,
    irs: Vec<Vec<f32>>,
    output: &mut [f32],
) {
    let client = R::client(device);

    let (cube_count, cube_dim) = {
        let props = &client.properties().hardware;

        // Use one-dimensional workgroup
        let dim_x = Ord::min(props.max_units_per_cube, output.len() as u32) / 4 + 1;
        let dim_y = 1;
        let dim_z = 1;

        let cube_dim = CubeDim::new(dim_x, dim_y, dim_z);

        // Number of workgroups needed
        let total_per_cube = dim_x * dim_y * dim_z;
        let cube_count = CubeCount::new_1d((output.len() as u32 + total_per_cube - 1) / total_per_cube);

        (cube_count, cube_dim)
    };

    let cascade_indexes: Vec<u32> = cascades.iter().map(|c| c.0).collect();
    let cascade_offsets: Vec<u32> = cascades.iter().map(|c| c.1).collect();
    let cascade_multipliers: Vec<f32> = cascades.iter().map(|c| c.2).collect();
    let cascade_len = cascades.len() as u32;

    let ir_len = irs[0].len() as u32;

    for ir in &irs {
        assert!(ir.len() as u32 == ir_len);
    }

    let ir_data: Vec<f32> = irs.into_iter().flatten().collect();

    let h_cascade_indexes = client.create(u32::as_bytes(&cascade_indexes));
    let h_cascade_offsets = client.create(u32::as_bytes(&cascade_offsets));
    let h_cascade_multipliers = client.create(f32::as_bytes(&cascade_multipliers));

    let h_ir_data = client.create(f32::as_bytes(&ir_data));

    let h_output = client.empty(output.len() * core::mem::size_of::<f32>());

    unsafe {
        flatten_cascades_kernel::launch_unchecked::<f32, R>(
            &client,
            cube_count,
            cube_dim,
            ArrayArg::from_raw_parts::<u32>(&h_cascade_indexes, cascade_indexes.len(), 1),
            ArrayArg::from_raw_parts::<u32>(&h_cascade_offsets, cascade_offsets.len(), 1),
            ArrayArg::from_raw_parts::<f32>(&h_cascade_multipliers, cascade_multipliers.len(), 1),
            ScalarArg::new(cascade_len),
            ArrayArg::from_raw_parts::<f32>(&h_ir_data, ir_data.len(), 1),
            ScalarArg::new(ir_len),
            ArrayArg::from_raw_parts::<f32>(&h_output, output.len(), 1),
            false,
        )
    };

    let output_buffer_u8 = client.read_one(h_output);
    let output_buffer_f32 = f32::from_bytes(&output_buffer_u8);

    output
        .iter_mut()
        .zip(output_buffer_f32.iter())
        .for_each(|(o, b)| {
            *o = *b;
        });
}

#[cube(launch_unchecked)]
fn flatten_cascades_kernel<F: Float>(
    cascade_index: &Array<u32>,
    cascade_offset: &Array<u32>,
    cascade_multiplier: &Array<F>,
    cascade_len: u32,
    ir_data: &Array<F>,
    ir_len: u32,
    output: &mut Array<F>,
    #[comptime] doublef: bool,
) {
    if doublef {
        if ABSOLUTE_POS < output.len() {
            // Use float-float accumulator instead of plain F
            let mut acc: DoubleF<F> = DoubleF::new();

            for i in 0..cascade_len {
                let index = cascade_index[i];
                let offset = cascade_offset[i];
                let multiplier = cascade_multiplier[i];

                let offset_cascade_index = ABSOLUTE_POS - offset;

                if offset_cascade_index < ir_len {
                    let ir_offset = index * ir_len;
                    let value = ir_data[ir_offset + offset_cascade_index] * multiplier;

                    // accumulate using float-float
                    acc.add(value); // convert if F is generic
                }
            }

            output[ABSOLUTE_POS] = acc.result();
        }
    } else {
        if ABSOLUTE_POS < output.len() {
            let mut acc = F::new(0.0);

            for i in 0..cascade_len {
                let index = cascade_index[i];
                let offset = cascade_offset[i];
                let multiplier = cascade_multiplier[i];

                let offset_cascade_index = ABSOLUTE_POS - offset;

                if offset_cascade_index < ir_len {
                    let ir_offset = index * ir_len;
                    let value = ir_data[ir_offset + offset_cascade_index] * multiplier;

                    acc = acc + value
                }
            }

            output[ABSOLUTE_POS] = acc;
        }
    }
}

#[derive(CubeType)]
struct DoubleF<F: Float> {
    hi: F,
    lo: F,
}

#[cube]
impl<F> DoubleF<F> where F: Float {
    fn new() -> DoubleF<F> {
        DoubleF::<F> {
            hi: F::new(0.0),
            lo: F::new(0.0)
        }
    }

    #[inline(always)]
    fn add(&mut self, x: F) {
        // Dekker’s 2Sum algorithm for float-float addition
        let s = self.hi + x;
        let v = s - self.hi;
        let e = (self.hi - (s - v)) + (x - v);
        self.hi = s;
        self.lo += e;
    }

    #[inline(always)]
    fn result(&self) -> F {
        self.hi + self.lo
    }
}
