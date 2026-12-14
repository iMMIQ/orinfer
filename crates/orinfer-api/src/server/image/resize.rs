//! Fast exact two-pass uint8 Catmull-Rom (Pillow bicubic) RGB8 resizer.
//!
//! Matches Pillow/torchvision's uint8 bicubic contract: separable horizontal
//! pass rounded and clamped to uint8 before the vertical pass, accelerated with
//! AArch64 NEON fixed-point multiply-accumulate and Rayon row parallelism.

use image::RgbImage;
use rayon::prelude::*;

const FIXED_SHIFT: i32 = 14;
const FIXED_SCALE: f64 = (1 << FIXED_SHIFT) as f64;
const FIXED_HALF: i32 = 1 << (FIXED_SHIFT - 1);

#[inline]
fn catmull_rom(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1.0 {
        (1.5 * ax - 2.5) * ax * ax + 1.0
    } else if ax < 2.0 {
        ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
    } else {
        0.0
    }
}

struct TapTable {
    starts: Vec<usize>,
    lens: Vec<usize>,
    offsets: Vec<usize>,
    weights: Vec<i16>,
}

impl TapTable {
    fn build(src_len: usize, dst_len: usize) -> Self {
        let ratio = src_len as f64 / dst_len as f64;
        let filter_scale = ratio.max(1.0);
        let support = 2.0 * filter_scale;
        let inv_scale = 1.0 / filter_scale;

        let mut starts = Vec::with_capacity(dst_len);
        let mut lens = Vec::with_capacity(dst_len);
        let mut offsets = Vec::with_capacity(dst_len);
        let mut weights = Vec::with_capacity(dst_len * ((support.ceil() as usize * 2) + 2));
        let mut raw = Vec::new();

        for dst in 0..dst_len {
            let center = (dst as f64 + 0.5) * ratio;
            let left = (center - support).floor().max(0.0) as usize;
            let right = ((center + support).ceil() as usize).min(src_len);
            let mut start = left.min(src_len.saturating_sub(1));
            let end = right.max(start + 1);

            raw.clear();
            let mut sum = 0.0_f64;
            for src in start..end {
                let w = catmull_rom((src as f64 + 0.5 - center) * inv_scale);
                raw.push(w);
                sum += w;
            }
            // Trim exact-zero edge taps so inner loops never waste cycles on zero weights.
            let mut first_nz = 0;
            while first_nz + 1 < raw.len() && raw[first_nz] == 0.0 {
                first_nz += 1;
            }
            let mut last_nz = raw.len();
            while last_nz > first_nz + 1 && raw[last_nz - 1] == 0.0 {
                last_nz -= 1;
            }
            start += first_nz;
            let slice = &raw[first_nz..last_nz];
            let inv_sum = if sum != 0.0 { 1.0 / sum } else { 0.0 };

            let offset = weights.len();
            let mut quantized_sum = 0_i32;
            let mut max_idx = 0usize;
            let mut max_abs = -1.0_f64;
            for (i, &w) in slice.iter().enumerate() {
                let norm = w * inv_sum;
                if norm.abs() > max_abs {
                    max_abs = norm.abs();
                    max_idx = i;
                }
                let q = (norm * FIXED_SCALE).round() as i32;
                quantized_sum += q;
                weights.push(q as i16);
            }
            // Ensure quantized weights sum to exact FIXED_SCALE so constant colors
            // map bit-identically without drift.
            let target = 1 << FIXED_SHIFT;
            if let Some(slot) = weights.get_mut(offset + max_idx) {
                *slot = (*slot as i32 + (target - quantized_sum)) as i16;
            }

            starts.push(start);
            lens.push(slice.len());
            offsets.push(offset);
        }

        Self {
            starts,
            lens,
            offsets,
            weights,
        }
    }
}

#[inline]
fn clamp_fixed_u8(acc: i32) -> u8 {
    ((acc + FIXED_HALF) >> FIXED_SHIFT).clamp(0, 255) as u8
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn horiz_row_rgb8_neon(src: &[u8], dst: &mut [u8], table: &TapTable) {
    use std::arch::aarch64::*;
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let w_all = table.weights.as_ptr();
    let dst_w = table.starts.len();

    for x in 0..dst_w {
        let start = table.starts[x];
        let len = table.lens[x];
        // SAFETY: `table.offsets[x] + len <= table.weights.len()` and `start + len <= src_w`.
        let (mut w_ptr, mut p) = unsafe { (w_all.add(table.offsets[x]), src_ptr.add(start * 3)) };
        let mut rem = len;

        let mut acc_r = 0_i32;
        let mut acc_g = 0_i32;
        let mut acc_b = 0_i32;

        if rem >= 8 {
            // SAFETY: Pure NEON zero-initialization and 8-pixel vectorized tap accumulation within
            // `start..start+len <= src_w` and `table.offsets[x]..+len`.
            unsafe {
                let mut vr = vdupq_n_s32(0);
                let mut vg = vdupq_n_s32(0);
                let mut vb = vdupq_n_s32(0);
                while rem >= 8 {
                    let rgb = vld3_u8(p);
                    let w = vld1q_s16(w_ptr);
                    let w_lo = vget_low_s16(w);
                    let w_hi = vget_high_s16(w);

                    let r16 = vreinterpretq_s16_u16(vmovl_u8(rgb.0));
                    let g16 = vreinterpretq_s16_u16(vmovl_u8(rgb.1));
                    let b16 = vreinterpretq_s16_u16(vmovl_u8(rgb.2));

                    vr = vmlal_s16(vr, vget_low_s16(r16), w_lo);
                    vr = vmlal_s16(vr, vget_high_s16(r16), w_hi);
                    vg = vmlal_s16(vg, vget_low_s16(g16), w_lo);
                    vg = vmlal_s16(vg, vget_high_s16(g16), w_hi);
                    vb = vmlal_s16(vb, vget_low_s16(b16), w_lo);
                    vb = vmlal_s16(vb, vget_high_s16(b16), w_hi);

                    p = p.add(24);
                    w_ptr = w_ptr.add(8);
                    rem -= 8;
                }
                acc_r = vaddvq_s32(vr);
                acc_g = vaddvq_s32(vg);
                acc_b = vaddvq_s32(vb);
            }
        }

        while rem > 0 {
            // SAFETY: Remaining taps stay strictly within `start..start+len <= src_w`.
            unsafe {
                let w = i32::from(*w_ptr);
                acc_r += i32::from(*p) * w;
                acc_g += i32::from(*p.add(1)) * w;
                acc_b += i32::from(*p.add(2)) * w;
                p = p.add(3);
                w_ptr = w_ptr.add(1);
            }
            rem -= 1;
        }

        // SAFETY: `x < dst_w` and `dst.len() == dst_w * 3`.
        unsafe {
            let out = dst_ptr.add(x * 3);
            *out = clamp_fixed_u8(acc_r);
            *out.add(1) = clamp_fixed_u8(acc_g);
            *out.add(2) = clamp_fixed_u8(acc_b);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn horiz_row_rgb8_scalar(src: &[u8], dst: &mut [u8], table: &TapTable) {
    for x in 0..table.starts.len() {
        let start = table.starts[x];
        let len = table.lens[x];
        let weights = &table.weights[table.offsets[x]..table.offsets[x] + len];
        let mut r = 0_i32;
        let mut g = 0_i32;
        let mut b = 0_i32;
        let base = start * 3;
        for (k, &w) in weights.iter().enumerate() {
            let w = i32::from(w);
            let idx = base + k * 3;
            r += i32::from(src[idx]) * w;
            g += i32::from(src[idx + 1]) * w;
            b += i32::from(src[idx + 2]) * w;
        }
        let out = x * 3;
        dst[out] = clamp_fixed_u8(r);
        dst[out + 1] = clamp_fixed_u8(g);
        dst[out + 2] = clamp_fixed_u8(b);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn vert_row_bytes_neon(
    src: &[u8],
    src_stride: usize,
    dst_row: &mut [u8],
    start: usize,
    weights: &[i16],
) {
    use std::arch::aarch64::*;
    let n = dst_row.len();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst_row.as_mut_ptr();
    let mut i = 0usize;

    // SAFETY: Each iteration processes 16 contiguous channel bytes within `0..n == src_stride`.
    unsafe {
        let half = vdupq_n_s32(FIXED_HALF);
        while i + 16 <= n {
            let mut acc0 = half;
            let mut acc1 = half;
            let mut acc2 = half;
            let mut acc3 = half;
            for (k, &w) in weights.iter().enumerate() {
                let row_ptr = src_ptr.add((start + k) * src_stride + i);
                let v = vld1q_u8(row_ptr);
                let lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v)));
                let hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(v)));
                let wv = vdup_n_s16(w);
                acc0 = vmlal_s16(acc0, vget_low_s16(lo), wv);
                acc1 = vmlal_s16(acc1, vget_high_s16(lo), wv);
                acc2 = vmlal_s16(acc2, vget_low_s16(hi), wv);
                acc3 = vmlal_s16(acc3, vget_high_s16(hi), wv);
            }
            let s0 = vshrq_n_s32::<FIXED_SHIFT>(acc0);
            let s1 = vshrq_n_s32::<FIXED_SHIFT>(acc1);
            let s2 = vshrq_n_s32::<FIXED_SHIFT>(acc2);
            let s3 = vshrq_n_s32::<FIXED_SHIFT>(acc3);
            let u01 = vcombine_u16(vqmovun_s32(s0), vqmovun_s32(s1));
            let u23 = vcombine_u16(vqmovun_s32(s2), vqmovun_s32(s3));
            let out = vcombine_u8(vqmovn_u16(u01), vqmovn_u16(u23));
            vst1q_u8(dst_ptr.add(i), out);
            i += 16;
        }
    }

    while i < n {
        let mut acc = 0_i32;
        for (k, &w) in weights.iter().enumerate() {
            acc += i32::from(src[(start + k) * src_stride + i]) * i32::from(w);
        }
        dst_row[i] = clamp_fixed_u8(acc);
        i += 1;
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn vert_row_bytes_scalar(
    src: &[u8],
    src_stride: usize,
    dst_row: &mut [u8],
    start: usize,
    weights: &[i16],
) {
    let n = dst_row.len();
    for i in 0..n {
        let mut acc = 0_i32;
        for (k, &w) in weights.iter().enumerate() {
            acc += i32::from(src[(start + k) * src_stride + i]) * i32::from(w);
        }
        dst_row[i] = clamp_fixed_u8(acc);
    }
}

/// Resize an interleaved `RGB8` image using separable two-pass uint8 Catmull-Rom
/// (matching Pillow's `Image.BICUBIC` rounding and clipping between passes).
pub(crate) fn resize_rgb8_catmull_rom(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> RgbImage {
    let (sw, sh, dw, dh) = (
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
    );
    assert_eq!(src.len(), sw * sh * 3);
    if sw == dw && sh == dh {
        return RgbImage::from_raw(dst_w, dst_h, src.to_vec()).expect("validated rgb8 extent");
    }

    let horiz_buf: Vec<u8>;
    let (mid, mid_w): (&[u8], usize) = if sw == dw {
        (src, sw)
    } else {
        let h_table = TapTable::build(sw, dw);
        let src_stride = sw * 3;
        let dst_stride = dw * 3;
        let mut out = vec![0u8; sh * dst_stride];
        let parallel = sh * dw >= 65_536;
        if parallel {
            out.par_chunks_exact_mut(dst_stride)
                .enumerate()
                .for_each(|(y, dst_row)| {
                    let src_row = &src[y * src_stride..(y + 1) * src_stride];
                    #[cfg(target_arch = "aarch64")]
                    // SAFETY: `src_row` has `sw * 3` bytes, `dst_row` has `dw * 3` bytes, and
                    // `h_table` indices are bounded by `sw`.
                    unsafe {
                        horiz_row_rgb8_neon(src_row, dst_row, &h_table);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    horiz_row_rgb8_scalar(src_row, dst_row, &h_table);
                });
        } else {
            for y in 0..sh {
                let src_row = &src[y * src_stride..(y + 1) * src_stride];
                let dst_row = &mut out[y * dst_stride..(y + 1) * dst_stride];
                #[cfg(target_arch = "aarch64")]
                // SAFETY: `src_row` has `sw * 3` bytes, `dst_row` has `dw * 3` bytes, and
                // `h_table` indices are bounded by `sw`.
                unsafe {
                    horiz_row_rgb8_neon(src_row, dst_row, &h_table);
                }
                #[cfg(not(target_arch = "aarch64"))]
                horiz_row_rgb8_scalar(src_row, dst_row, &h_table);
            }
        }
        horiz_buf = out;
        (&horiz_buf, dw)
    };

    if sh == dh {
        return RgbImage::from_raw(dst_w, dst_h, mid.to_vec()).expect("validated rgb8 extent");
    }

    let v_table = TapTable::build(sh, dh);
    let stride = mid_w * 3;
    let mut out = vec![0u8; dh * stride];
    let parallel = dh * mid_w >= 65_536;
    if parallel {
        out.par_chunks_exact_mut(stride)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let start = v_table.starts[y];
                let off = v_table.offsets[y];
                let weights = &v_table.weights[off..off + v_table.lens[y]];
                #[cfg(target_arch = "aarch64")]
                // SAFETY: `start + weights.len() <= sh` and `dst_row.len() == stride`.
                unsafe {
                    vert_row_bytes_neon(mid, stride, dst_row, start, weights);
                }
                #[cfg(not(target_arch = "aarch64"))]
                vert_row_bytes_scalar(mid, stride, dst_row, start, weights);
            });
    } else {
        for y in 0..dh {
            let start = v_table.starts[y];
            let off = v_table.offsets[y];
            let weights = &v_table.weights[off..off + v_table.lens[y]];
            let dst_row = &mut out[y * stride..(y + 1) * stride];
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `start + weights.len() <= sh` and `dst_row.len() == stride`.
            unsafe {
                vert_row_bytes_neon(mid, stride, dst_row, start, weights);
            }
            #[cfg(not(target_arch = "aarch64"))]
            vert_row_bytes_scalar(mid, stride, dst_row, start, weights);
        }
    }

    RgbImage::from_raw(dst_w, dst_h, out).expect("validated rgb8 extent")
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::imageops::FilterType;

    fn pattern_image(w: u32, h: u32) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| {
            let edge = if (x % 37 == 0) || (y % 29 == 0) {
                250
            } else {
                ((x * 7 + y * 13) % 256) as u8
            };
            image::Rgb([edge, ((x * 3 + y * 5) % 256) as u8, ((x ^ y) % 256) as u8])
        })
    }

    #[test]
    fn fast_catmull_rom_matches_two_pass_reference_across_scales() {
        for (sw, sh, dw, dh) in [
            (640, 360, 320, 192),
            (301, 207, 308, 224),
            (191, 107, 96, 64),
            (128, 128, 256, 256),
            (256, 256, 256, 256),
            (512, 256, 256, 256),
            (256, 512, 256, 256),
        ] {
            let src = pattern_image(sw, sh);
            let h_ref = image::imageops::resize(&src, dw, sh, FilterType::CatmullRom);
            let expected = image::imageops::resize(&h_ref, dw, dh, FilterType::CatmullRom);
            let actual = resize_rgb8_catmull_rom(src.as_raw(), sw, sh, dw, dh);
            assert_eq!(actual.dimensions(), expected.dimensions());

            let mut max_diff = 0i32;
            let mut sum_diff = 0u64;
            for (&a, &e) in actual.as_raw().iter().zip(expected.as_raw()) {
                let d = (i32::from(a) - i32::from(e)).abs();
                max_diff = max_diff.max(d);
                sum_diff += d as u64;
            }
            let mae = sum_diff as f64 / actual.as_raw().len() as f64;
            assert!(
                max_diff <= 1 && mae < 0.05,
                "{sw}x{sh}->{dw}x{dh}: max_diff={max_diff} mae={mae:.4}"
            );
        }
    }

    #[test]
    fn fast_catmull_rom_preserves_solid_colors_exactly() {
        for rgb in [[0u8, 0, 0], [255, 255, 255], [127, 64, 193]] {
            let src = RgbImage::from_pixel(313, 197, image::Rgb(rgb));
            let actual = resize_rgb8_catmull_rom(src.as_raw(), 313, 197, 160, 128);
            assert!(actual.pixels().all(|p| p.0 == rgb));
        }
    }
}
