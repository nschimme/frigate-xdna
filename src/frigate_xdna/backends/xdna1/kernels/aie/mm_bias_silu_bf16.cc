//===- mm_bias_silu_bf16.cc -------------------------------------*- C++ -*-===//
// Fused GEMM epilogue for XDNA1 (AIE2): f32 accumulator tile + bias row (read from the extra B tile) ->
// SiLU (table tanh, as in mm_activation_epilogue.cc) -> bf16, same micro-tile order in and out.
// Derived from mlir-aie aie_kernels/transformer/mm_activation_epilogue.cc
// (Copyright (C) 2026 Advanced Micro Devices, Inc., SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception).
// Modified for frigate-xdna (XDNA1 backend): bias row read from an extra B tile, bf16 store, border mask,
// RTP-driven tile geometry; changes are recorded in this repository's git history.
// Licence text: licenses/Apache-2.0-with-LLVM-exception.txt
//===----------------------------------------------------------------------===//
#include "aie_kernel_utils.h"
#include "common/activations.h"
#include <aie_api/aie.hpp>
#include <stdint.h>

using namespace aie;

// Row validity for the border re-zero: a flat output row r with column c = r % wp is valid iff c_lo <= c <= c_hi and r < hwp; everything
// else (border columns, bottom border, spill) is zeroed for the next consumer. Std layout (wp = W + 2, r = 0 at data (0, -1)): c_lo = 1,
// c_hi = W; shared-border layout (wp = W + 1, r = 0 at data (0, 0)): c_lo = 0, c_hi = W - 1.
static inline unsigned group_row_mask16(int32_t &r, int32_t &c, int32_t wp, int32_t hwp, int32_t c_lo, int32_t c_hi) {
  unsigned m16 = 0;
  for (int i = 0; i < 4; i++) {
    if (c >= c_lo && c <= c_hi && r < hwp)
      m16 |= (0xFu << (i * 4));
    r++;
    c++;
    if (c == wp)
      c = 0;
  }
  return m16;
}

// tanh of n_vec x 16 bf16 lanes. AIE2 reads a table; AIE2P (XDNA2) has a native tanh and
// no lut_map_bf16. The AIE2P path is untuned and has never run on hardware.
static inline void tanh_pass(bfloat16 *__restrict in, bfloat16 *__restrict out,
                             int n_vec) {
#if __AIE_ARCH__ == 21
  for (int i = 0; i < n_vec; i++)
    aie::store_v(out + i * 16, tanh_bf16_v16(aie::accum<accfloat, 16>(
                                   aie::load_v<16>(in + i * 16))));
#else
  lut_map_bf16<4, true>(in, out, n_vec * 16, [](aie::vector<bfloat16, 16> xh) {
    return tanh_lut_bf16(xh);
  });
#endif
}

extern "C" {

// acc: rows x 32 f32 in 4x4 micro-tile order; btile: 32x32 bf16 bias tile in the matmul's B micro-tile order (row 0 =
// bias; bias[c] at (c / 4) * 32 + c % 4); out: rows x 32 bf16, same micro-tile order. mode 1 = bias + SiLU, 0 = bias only.
// Border re-zero: this tile's first absolute flat row is r0 = r_start + mb_idx * r_step.
void mm_bias_silu_bf16(const float *__restrict acc,
                       const bfloat16 *__restrict btile,
                       bfloat16 *__restrict out, int32_t rows, int32_t mode,
                       int32_t mb_idx, int32_t r_start, int32_t r_step,
                       int32_t wp, int32_t hwp, int32_t mask_on, int32_t c_lo, int32_t c_hi) {
  event0();
  aie::set_rounding(aie::rounding_mode::conv_even); // as the stock epilogue's build does (set_rounding_conv_even)
  alignas(64) float bias_lane[8][16];
  alignas(32) bfloat16 bdup[16];
  for (int nb = 0; nb < 8; nb++) {
    const bfloat16 b0 = btile[nb * 32 + 0];
    const bfloat16 b1 = btile[nb * 32 + 1];
    const bfloat16 b2 = btile[nb * 32 + 2];
    const bfloat16 b3 = btile[nb * 32 + 3];
    for (int l = 0; l < 16; l += 4) {
      bdup[l + 0] = b0;
      bdup[l + 1] = b1;
      bdup[l + 2] = b2;
      bdup[l + 3] = b3;
    }
    aie::accum<accfloat, 16> ba;
    ba.from_vector(aie::load_v<16>(bdup));
    aie::store_v(bias_lane[nb], ba.template to_vector<float>());
  }
  const int32_t r0 = r_start + mb_idx * r_step;
  int32_t r = r0;
  int32_t c = mask_on ? (r0 % wp) : 0;
  const int groups = rows * 32 / 128; // 8 micro-tiles (16 elements) per group = 4 rows
  const aie::vector<float, 16> zero_f = aie::zeros<float, 16>();
  const aie::vector<bfloat16, 16> zero_bf16 = aie::zeros<bfloat16, 16>();
  if (mode == 0) {
    for (int g = 0; g < groups; g++) {
      const unsigned m16 = mask_on ? group_row_mask16(r, c, wp, hwp, c_lo, c_hi) : 0xFFFFu;
      const float *__restrict src = acc + g * 128;
      bfloat16 *__restrict dst = out + g * 128;
      if (m16 == 0) {
        for (int nb = 0; nb < 8; nb++)
          aie::store_v(dst + nb * 16, zero_bf16);
      } else {
        const aie::mask<16> mk = aie::mask<16>::from_uint32(m16);
        for (int nb = 0; nb < 8; nb++) {
          aie::vector<float, 16> x = aie::add(
              aie::load_v<16>(src + nb * 16), aie::load_v<16>(bias_lane[nb]));
          aie::accum<accfloat, 16> o;
          o.from_vector(aie::select(zero_f, x, mk));
          aie::store_v(dst + nb * 16, o.to_vector<bfloat16>());
        }
      }
    }
  } else {
    const aie::vector<bfloat16, 16> half = aie::broadcast<bfloat16, 16>(0.5f);
    aie::accum<accfloat, 16> half_acc;
    half_acc.from_vector(half);
    alignas(64) bfloat16 xb_buf[16 * 16];
    alignas(64) bfloat16 t_buf[16 * 16];
    for (int g0 = 0; g0 < groups; g0 += 2) {
      const int rem = groups - g0;
      const int g_cnt = rem < 2 ? rem : 2;
      const int n_vec = g_cnt * 8;
      unsigned masks[2];
      unsigned any_mask = 0;
      for (int k = 0; k < g_cnt; k++) {
        masks[k] = mask_on ? group_row_mask16(r, c, wp, hwp, c_lo, c_hi) : 0xFFFFu;
        any_mask |= masks[k];
      }
      const float *__restrict acc_blk = acc + g0 * 128;
      bfloat16 *__restrict out_blk = out + g0 * 128;
      if (any_mask == 0) {
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_MIN_ITERATION_COUNT(8)
        for (int i = 0; i < n_vec; i++)
          aie::store_v(out_blk + i * 16, zero_bf16);
        continue;
      }
      // Pass 1: acc + bias -> bf16 xb (xb_buf) & 0.5*xb (out_blk)
      AIE_PREPARE_FOR_PIPELINING
      AIE_LOOP_MIN_ITERATION_COUNT(8)
      for (int i = 0; i < n_vec; i++) {
        aie::accum<accfloat, 16> xf;
        xf.from_vector(aie::add(aie::load_v<16>(acc_blk + i * 16),
                                aie::load_v<16>(bias_lane[i & 7])));
        aie::vector<bfloat16, 16> xb = xf.to_vector<bfloat16>();
        aie::store_v(xb_buf + i * 16, xb);
        aie::store_v(out_blk + i * 16,
                     aie::mul(xb, half).template to_vector<bfloat16>());
      }
      // Pass 2: batched LUT tanh(xh) from out_blk -> t_buf (4 vectors/trip overlapped)
      tanh_pass(out_blk, t_buf, n_vec);
      // Pass 3: sig = 0.5 + 0.5*t, y = select(0, xb * sig, mk) -> out_blk
      for (int k = 0; k < g_cnt; k++) {
        const unsigned m16 = masks[k];
        bfloat16 *__restrict dst = out_blk + k * 128;
        if (m16 == 0) {
          for (int nb = 0; nb < 8; nb++)
            aie::store_v(dst + nb * 16, zero_bf16);
        } else {
          const aie::mask<16> mk = aie::mask<16>::from_uint32(m16);
          const bfloat16 *__restrict xb_g = xb_buf + k * 128;
          const bfloat16 *__restrict t_g = t_buf + k * 128;
          AIE_PREPARE_FOR_PIPELINING
          AIE_LOOP_MIN_ITERATION_COUNT(8)
          for (int nb = 0; nb < 8; nb++) {
            aie::vector<bfloat16, 16> t = aie::load_v<16>(t_g + nb * 16);
            aie::vector<bfloat16, 16> xb = aie::load_v<16>(xb_g + nb * 16);
            aie::vector<bfloat16, 16> sig =
                aie::mac(half_acc, t, half).template to_vector<bfloat16>();
            aie::vector<bfloat16, 16> y =
                aie::mul(xb, sig).template to_vector<bfloat16>();
            aie::store_v(dst + nb * 16, aie::select(zero_bf16, y, mk));
          }
        }
      }
    }
  }
  event1();
}

} // extern "C"
