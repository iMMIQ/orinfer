/* Fast C11 OpenMP converter: official F8_E4M3 + F8_E8M0 Engram rows -> i8-f32-g32-v1 records.
 *
 * Each output row packs `width` int8 values followed by `width / 32` little-endian float32 scales
 * so online DMA gathers read one contiguous 288-byte record per row (for width=256).
 */

#include <math.h>
#include <omp.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline int8_t clamp_i8(float x) {
    float r = nearbyintf(x);
    if (r < -127.0f) return -127;
    if (r > 127.0f) return 127;
    return (int8_t)r;
}

void orinfer_engram_fp8_to_i8_records(
    const uint8_t *fp8_weights,
    const uint8_t *ue8m0_scales,
    const float *fp8_lut,
    size_t rows,
    size_t width,
    uint8_t *out_records,
    int n_threads,
    double *err_out,
    double *energy_out
) {
    const size_t groups = width / 32;
    const size_t row_bytes = width + groups * sizeof(float);
    const int threads = n_threads > 0 ? n_threads : 1;
    double total_err = 0.0;
    double total_energy = 0.0;

#pragma omp parallel for num_threads(threads) reduction(+:total_err,total_energy) schedule(static)
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *w_row = fp8_weights + r * width;
        const uint8_t *s_row = ue8m0_scales + r * groups;
        uint8_t *rec = out_records + r * row_bytes;
        int8_t *q_row = (int8_t *)rec;
        uint8_t *scale_dst = rec + width;

        for (size_t g = 0; g < groups; ++g) {
            float vals[32];
            int8_t q0[32];
            int8_t q1[32];
            const uint8_t exp_bits = s_row[g];
            const float block_scale = (exp_bits == 255) ? 0.0f : ldexpf(1.0f, (int)exp_bits - 127);
            const uint8_t *wg = w_row + g * 32;

            float amax = 0.0f;
            double energy = 0.0;
            for (size_t j = 0; j < 32; ++j) {
                float v = fp8_lut[wg[j]] * block_scale;
                if (!isfinite(v)) v = 0.0f;
                vals[j] = v;
                float a = fabsf(v);
                if (a > amax) amax = a;
                energy += (double)v * (double)v;
            }
            total_energy += energy;

            int8_t *qg = q_row + g * 32;
            float best_scale = 1e-30f;
            if (amax <= 1e-30f) {
                memset(qg, 0, 32);
                memcpy(scale_dst + g * sizeof(float), &best_scale, sizeof(float));
                continue;
            }

            /* Candidate 0: symmetric minmax scale = amax / 127.0 */
            float s0 = amax / 127.0f;
            if (s0 < 1e-30f) s0 = 1e-30f;
            float inv_s0 = 1.0f / s0;
            double num0 = 0.0;
            double den0 = 0.0;
            double err0 = 0.0;
            for (size_t j = 0; j < 32; ++j) {
                int8_t q = clamp_i8(vals[j] * inv_s0);
                q0[j] = q;
                double qd = (double)q;
                double vd = (double)vals[j];
                num0 += vd * qd;
                den0 += qd * qd;
                double d = vd - (double)s0 * qd;
                err0 += d * d;
            }

            best_scale = s0;
            double best_err = err0;
            const int8_t *best_q = q0;

            /* Candidate 1: 1-step least-squares scale refinement */
            if (den0 >= 1e-30 && num0 > 0.0) {
                float s1 = (float)(num0 / den0);
                if (isfinite(s1) && s1 >= 1e-30f) {
                    float inv_s1 = 1.0f / s1;
                    double num1 = 0.0;
                    double den1 = 0.0;
                    for (size_t j = 0; j < 32; ++j) {
                        int8_t q = clamp_i8(vals[j] * inv_s1);
                        q1[j] = q;
                        double qd = (double)q;
                        num1 += (double)vals[j] * qd;
                        den1 += qd * qd;
                    }
                    if (den1 >= 1e-30 && num1 > 0.0) {
                        float s1_ls = (float)(num1 / den1);
                        if (isfinite(s1_ls) && s1_ls >= 1e-30f) {
                            double err1 = 0.0;
                            for (size_t j = 0; j < 32; ++j) {
                                double d = (double)vals[j] - (double)s1_ls * (double)q1[j];
                                err1 += d * d;
                            }
                            if (err1 < best_err) {
                                best_err = err1;
                                best_scale = s1_ls;
                                best_q = q1;
                            }
                        }
                    }
                }
            }

            memcpy(qg, best_q, 32);
            memcpy(scale_dst + g * sizeof(float), &best_scale, sizeof(float));
            total_err += best_err;
        }
    }

    if (err_out) *err_out = total_err;
    if (energy_out) *energy_out = total_energy;
}
