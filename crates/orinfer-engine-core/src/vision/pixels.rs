//! Exact checkpoint pixel packing shared by CUDA and Ascend frontends.
use super::{ImageInput, ImageLayout, Precision, VisionSpec};
use crate::artifact::Result;
use rayon::prelude::*;
use std::sync::OnceLock;

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn store_u8x8_as_f16(v: std::arch::aarch64::uint8x8_t, dst: *mut u8) {
    use std::arch::aarch64::*;
    // SAFETY: Caller guarantees `dst` has 16 writable bytes. Baseline ARMv8.0-A
    // AdvSIMD FDIV/FSUB/FCVTN/FCVTN2 matches `half::f16::from_f32(x / 127.5 - 1.0)` bit-for-bit.
    unsafe {
        let u16v = vmovl_u8(v);
        let c127_5 = vdupq_n_f32(127.5);
        let c1_0 = vdupq_n_f32(1.0);
        let a = vsubq_f32(
            vdivq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16v))), c127_5),
            c1_0,
        );
        let b = vsubq_f32(
            vdivq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16v))), c127_5),
            c1_0,
        );
        core::arch::asm!(
            "fcvtn {h:v}.4h, {a:v}.4s",
            "fcvtn2 {h:v}.8h, {b:v}.4s",
            "st1 {{{h:v}.16b}}, [{dst}]",
            h = out(vreg) _,
            a = in(vreg) a,
            b = in(vreg) b,
            dst = in(reg) dst,
            options(nostack),
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn store_u8x8_as_bf16(v: std::arch::aarch64::uint8x8_t, dst: *mut u8) {
    use std::arch::aarch64::*;
    // SAFETY: Caller guarantees `dst` has 16 writable bytes. Inputs are finite in [-1.0, 1.0],
    // so RN-to-even rounding `bits + 0x7FFF + ((bits >> 16) & 1) >> 16` matches `half::bf16::from_f32` bit-for-bit.
    unsafe {
        let u16v = vmovl_u8(v);
        let c127_5 = vdupq_n_f32(127.5);
        let c1_0 = vdupq_n_f32(1.0);
        let a = vreinterpretq_u32_f32(vsubq_f32(
            vdivq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16v))), c127_5),
            c1_0,
        ));
        let b = vreinterpretq_u32_f32(vsubq_f32(
            vdivq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16v))), c127_5),
            c1_0,
        ));
        let round = vdupq_n_u32(0x7FFF);
        let one = vdupq_n_u32(1);
        let ba = vshrn_n_u32::<16>(vaddq_u32(
            a,
            vaddq_u32(round, vandq_u32(vshrq_n_u32::<16>(a), one)),
        ));
        let bb = vshrn_n_u32::<16>(vaddq_u32(
            b,
            vaddq_u32(round, vandq_u32(vshrq_n_u32::<16>(b), one)),
        ));
        vst1q_u8(dst, vreinterpretq_u8_u16(vcombine_u16(ba, bb)));
    }
}

#[inline]
fn pack_rgb_row_channels(
    src_row: &[u8],
    dst_r: &mut [u8],
    dst_g: &mut [u8],
    dst_b: &mut [u8],
    dtype: Precision,
    table: &[[u8; 2]; 256],
) {
    let patch = dst_r.len() / 2;
    let mut col = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let sp = src_row.as_ptr();
        let rp = dst_r.as_mut_ptr();
        let gp = dst_g.as_mut_ptr();
        let bp = dst_b.as_mut_ptr();
        while col + 16 <= patch {
            // SAFETY: `col + 16 <= patch`, so `src_row` has 48 readable bytes and each dst has 32 writable bytes.
            unsafe {
                let rgb = vld3q_u8(sp.add(col * 3));
                match dtype {
                    Precision::F16 => {
                        store_u8x8_as_f16(vget_low_u8(rgb.0), rp.add(col * 2));
                        store_u8x8_as_f16(vget_high_u8(rgb.0), rp.add((col + 8) * 2));
                        store_u8x8_as_f16(vget_low_u8(rgb.1), gp.add(col * 2));
                        store_u8x8_as_f16(vget_high_u8(rgb.1), gp.add((col + 8) * 2));
                        store_u8x8_as_f16(vget_low_u8(rgb.2), bp.add(col * 2));
                        store_u8x8_as_f16(vget_high_u8(rgb.2), bp.add((col + 8) * 2));
                    }
                    Precision::Bf16 => {
                        store_u8x8_as_bf16(vget_low_u8(rgb.0), rp.add(col * 2));
                        store_u8x8_as_bf16(vget_high_u8(rgb.0), rp.add((col + 8) * 2));
                        store_u8x8_as_bf16(vget_low_u8(rgb.1), gp.add(col * 2));
                        store_u8x8_as_bf16(vget_high_u8(rgb.1), gp.add((col + 8) * 2));
                        store_u8x8_as_bf16(vget_low_u8(rgb.2), bp.add(col * 2));
                        store_u8x8_as_bf16(vget_high_u8(rgb.2), bp.add((col + 8) * 2));
                    }
                }
            }
            col += 16;
        }
        while col + 8 <= patch {
            // SAFETY: `col + 8 <= patch`, so `src_row` has 24 readable bytes and each dst has 16 writable bytes.
            unsafe {
                let rgb = vld3_u8(sp.add(col * 3));
                match dtype {
                    Precision::F16 => {
                        store_u8x8_as_f16(rgb.0, rp.add(col * 2));
                        store_u8x8_as_f16(rgb.1, gp.add(col * 2));
                        store_u8x8_as_f16(rgb.2, bp.add(col * 2));
                    }
                    Precision::Bf16 => {
                        store_u8x8_as_bf16(rgb.0, rp.add(col * 2));
                        store_u8x8_as_bf16(rgb.1, gp.add(col * 2));
                        store_u8x8_as_bf16(rgb.2, bp.add(col * 2));
                    }
                }
            }
            col += 8;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = dtype;

    while col < patch {
        let base = col * 3;
        let out = col * 2;
        dst_r[out..out + 2].copy_from_slice(&table[src_row[base] as usize]);
        dst_g[out..out + 2].copy_from_slice(&table[src_row[base + 1] as usize]);
        dst_b[out..out + 2].copy_from_slice(&table[src_row[base + 2] as usize]);
        col += 1;
    }
}

/// The caller validates image geometry with `feature_count` before packing.
pub fn encode(image: &ImageInput, spec: &VisionSpec) -> Result<Vec<u8>> {
    let logical = spec.patch_values()?;
    let stride = spec.encoder_patch_values()? * 2;
    let bytes = image
        .grid_height
        .checked_mul(image.grid_width)
        .and_then(|n| n.checked_mul(stride))
        .ok_or("Image upload extent overflow")?;
    let mut output = vec![0u8; bytes];
    if image.rgb.is_empty() {
        #[cfg(target_arch = "aarch64")]
        if matches!(spec.dtype, Precision::F16) {
            use std::arch::aarch64::vld1q_f32;
            for (source, destination) in image
                .pixels
                .chunks_exact(logical)
                .zip(output.chunks_exact_mut(stride))
            {
                let mut i = 0usize;
                while i + 8 <= logical {
                    // SAFETY: `i + 8 <= logical == source.len()` and `2 * (i + 8) <= stride == destination.len()`.
                    // Baseline ARMv8.0-A AdvSIMD FCVTN/FCVTN2 converts eight f32 pixels to IEEE-754 RN f16.
                    unsafe {
                        let a = vld1q_f32(source.as_ptr().add(i));
                        let b = vld1q_f32(source.as_ptr().add(i + 4));
                        let dst = destination.as_mut_ptr().add(i * 2);
                        core::arch::asm!(
                            "fcvtn {h:v}.4h, {a:v}.4s",
                            "fcvtn2 {h:v}.8h, {b:v}.4s",
                            "st1 {{{h:v}.16b}}, [{dst}]",
                            h = out(vreg) _,
                            a = in(vreg) a,
                            b = in(vreg) b,
                            dst = in(reg) dst,
                            options(nostack),
                        );
                    }
                    i += 8;
                }
                for (&value, target) in source[i..]
                    .iter()
                    .zip(destination[i * 2..logical * 2].as_chunks_mut::<2>().0)
                {
                    target.copy_from_slice(&half::f16::from_f32(value).to_le_bytes());
                }
            }
            return Ok(output);
        }
        let write = |output: &mut [u8], convert: fn(f32) -> [u8; 2]| {
            for (source, destination) in image
                .pixels
                .chunks_exact(logical)
                .zip(output.chunks_exact_mut(stride))
            {
                for (&value, target) in source
                    .iter()
                    .zip(destination[..logical * 2].as_chunks_mut::<2>().0)
                {
                    target.copy_from_slice(&convert(value));
                }
            }
        };
        match spec.dtype {
            Precision::F16 => write(&mut output, |v| half::f16::from_f32(v).to_le_bytes()),
            Precision::Bf16 => write(&mut output, |v| half::bf16::from_f32(v).to_le_bytes()),
        }
        return Ok(output);
    }
    // RGB8 has only 256 normalized values. These tables preserve the scalar
    // division and rounding exactly while avoiding per-pixel conversion work.
    static FP16: OnceLock<[[u8; 2]; 256]> = OnceLock::new();
    static BF16: OnceLock<[[u8; 2]; 256]> = OnceLock::new();
    let table = match spec.dtype {
        Precision::F16 => FP16.get_or_init(|| {
            std::array::from_fn(|i| half::f16::from_f32(i as f32 / 127.5 - 1.0).to_le_bytes())
        }),
        Precision::Bf16 => BF16.get_or_init(|| {
            std::array::from_fn(|i| half::bf16::from_f32(i as f32 / 127.5 - 1.0).to_le_bytes())
        }),
    };
    let patch = spec.patch_size;
    let temporal = spec.temporal_patch_size;
    let merge = if spec.layout == ImageLayout::DeepseekV41 {
        1
    } else {
        spec.merge_size
    };
    let width = image.grid_width * patch;
    let blocks_h = image.grid_height / merge;
    let blocks_w = image.grid_width / merge;
    let plane_bytes = patch * patch * 2;
    let channel_stride = plane_bytes * temporal;
    let row_bytes = patch * 2;
    let block_row_bytes = blocks_w * merge * merge * stride;
    if block_row_bytes == 0 || blocks_h * block_row_bytes != output.len() {
        return Err("Image packing grid differs".into());
    }

    let pack_block_row = |br: usize, row_output: &mut [u8]| {
        let mut patches = row_output.chunks_exact_mut(stride);
        for bc in 0..blocks_w {
            for inner in 0..merge * merge {
                let y = (br * merge + inner / merge) * patch;
                let x = (bc * merge + inner % merge) * patch;
                let destination = patches.next().expect("validated patch slice");
                let (ch0, rest) = destination.split_at_mut(channel_stride);
                let (ch1, rest) = rest.split_at_mut(channel_stride);
                let ch2 = &mut rest[..channel_stride];
                for row in 0..patch {
                    let src_first = ((y + row) * width + x) * 3;
                    let src_row = &image.rgb[src_first..src_first + patch * 3];
                    let dst_off = row * row_bytes;
                    pack_rgb_row_channels(
                        src_row,
                        &mut ch0[dst_off..dst_off + row_bytes],
                        &mut ch1[dst_off..dst_off + row_bytes],
                        &mut ch2[dst_off..dst_off + row_bytes],
                        spec.dtype,
                        table,
                    );
                }
                for t in 1..temporal {
                    let dst_off = t * plane_bytes;
                    ch0.copy_within(0..plane_bytes, dst_off);
                    ch1.copy_within(0..plane_bytes, dst_off);
                    ch2.copy_within(0..plane_bytes, dst_off);
                }
            }
        }
    };

    if image.grid_height * image.grid_width >= 256 {
        output
            .par_chunks_exact_mut(block_row_bytes)
            .enumerate()
            .for_each(|(br, row_output)| pack_block_row(br, row_output));
    } else {
        for (br, row_output) in output.chunks_exact_mut(block_row_bytes).enumerate() {
            pack_block_row(br, row_output);
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_rgb_matches_scalar_reference_for_both_layouts_and_precisions() {
        for deepseek in [false, true] {
            let spec = serde_json::json!({"layout":if deepseek {"deepseek_v41"}else{"qwen"},"dtype":"bf16","max_image_tokens":1024,"hidden":5120,"patch_size":if deepseek {14}else{16},"temporal_patch_size":if deepseek {1}else{2},"merge_size":if deepseek {3}else{2},"max_patches":64,"max_features":64,"pixels":"p","grid":"g","length":"n","output":"o","features":"f","feature_index":"i","mrope_positions":"r","plans":[{"patches":64,"program":"v"}],"image_token_id":10,"vision_start_token_id":11,"vision_end_token_id":12});
            let mut spec: VisionSpec = serde_json::from_value(spec).unwrap();
            let h = if deepseek { 3 } else { 2 };
            let mut image = ImageInput {
                grid_height: h,
                grid_width: 4,
                rgb: (0..h * 4 * spec.patch_size * spec.patch_size * 3)
                    .map(|i| (i * 37 % 256) as u8)
                    .collect(),
                ..Default::default()
            };
            for precision in [Precision::F16, Precision::Bf16] {
                spec.dtype = precision;
                spec.pixel_stride = Some(spec.patch_values().unwrap() + 32);
                spec.feature_count(&image).unwrap();
                let reference: Vec<_> = image
                    .encoded(&spec)
                    .flat_map(|v| match precision {
                        Precision::F16 => half::f16::from_f32(v).to_le_bytes(),
                        Precision::Bf16 => half::bf16::from_f32(v).to_le_bytes(),
                    })
                    .collect();
                assert_eq!(encode(&image, &spec).unwrap(), reference);
            }
            image.pixels = image.normalized(&spec).collect();
            image.rgb.clear();
            let reference: Vec<_> = image
                .encoded(&spec)
                .flat_map(|v| half::bf16::from_f32(v).to_le_bytes())
                .collect();
            assert_eq!(encode(&image, &spec).unwrap(), reference);
        }
    }

    #[test]
    fn parallel_rgb_packing_covers_all_256_values_bit_identically() {
        let spec_json = serde_json::json!({"layout":"qwen","dtype":"f16","max_image_tokens":1024,"hidden":2048,"patch_size":16,"temporal_patch_size":2,"merge_size":2,"max_patches":512,"max_features":128,"pixels":"p","grid":"g","length":"n","output":"o","features":"f","feature_index":"i","mrope_positions":"r","plans":[{"patches":512,"program":"v"}],"image_token_id":10,"vision_start_token_id":11,"vision_end_token_id":12});
        let mut spec: VisionSpec = serde_json::from_value(spec_json).unwrap();
        let image = ImageInput {
            grid_height: 16,
            grid_width: 16,
            rgb: (0..16 * 16 * 16 * 16 * 3)
                .map(|i| (i % 256) as u8)
                .collect(),
            ..Default::default()
        };
        for precision in [Precision::F16, Precision::Bf16] {
            spec.dtype = precision;
            let reference: Vec<_> = image
                .encoded(&spec)
                .flat_map(|v| match precision {
                    Precision::F16 => half::f16::from_f32(v).to_le_bytes(),
                    Precision::Bf16 => half::bf16::from_f32(v).to_le_bytes(),
                })
                .collect();
            assert_eq!(encode(&image, &spec).unwrap(), reference);
        }
    }
}
