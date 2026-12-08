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

struct bf16_split {
  aie::vector<bfloat16, 16> hi;
  aie::vector<bfloat16, 16> lo;
};

static inline aie::vector<float, 16>
mul_split(const bf16_split &x, const aie::vector<bfloat16, 16> &y) {
  return aie::mac(aie::mul(x.hi, y), x.lo, y).to_vector<float>();
}

static inline bf16_split split_f32_trunc(const aie::vector<float, 16> &x) {
  aie::vector<int32_t, 16> bits = x.cast_to<int32_t>();
  aie::vector<int32_t, 16> hi_bits =
      aie::bit_and(bits, aie::broadcast<int32_t, 16>((int32_t)0xffff0000));
  bf16_split s;
  s.hi = aie::filter_odd(bits.cast_to<int16_t>(), 1).cast_to<bfloat16>();
  aie::accum<accfloat, 16> r;
  r.from_vector(aie::sub(x, hi_bits.cast_to<float>()));
  s.lo = r.to_vector<bfloat16>();
  return s;
}

static inline aie::vector<float, 16> silu_lut(aie::vector<float, 16> x) {
  const aie::vector<bfloat16, 16> half = aie::broadcast<bfloat16, 16>(0.5f);
  aie::accum<accfloat, 16> half_acc;
  half_acc.from_vector(half);
  bf16_split xs = split_f32_trunc(x);
  aie::accum<accfloat, 16> a;
  a.from_vector(x);
  aie::vector<bfloat16, 16> t =
      tanh_bf16_v16(aie::mul(a.to_vector<bfloat16>(), half));
  aie::vector<bfloat16, 16> sig =
      aie::mac(half_acc, t, half).to_vector<bfloat16>();
  return mul_split(xs, sig);
}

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
  for (int nb = 0; nb < 8; nb++)
    for (int l = 0; l < 16; l++)
      bias_lane[nb][l] = (float)btile[nb * 32 + (l & 3)];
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
    for (int g = 0; g < groups; g++) {
      const unsigned m16 = mask_on ? group_row_mask16(r, c, wp, hwp, c_lo, c_hi) : 0xFFFFu;
      const float *__restrict src = acc + g * 128;
      bfloat16 *__restrict dst = out + g * 128;
      if (m16 == 0) {
        for (int nb = 0; nb < 8; nb++)
          aie::store_v(dst + nb * 16, zero_bf16);
      } else {
        const aie::mask<16> mk = aie::mask<16>::from_uint32(m16);
        aie::vector<float, 16> prev = silu_lut(
            aie::add(aie::load_v<16>(src), aie::load_v<16>(bias_lane[0])));
        AIE_PREPARE_FOR_PIPELINING
        AIE_TRY_INITIATION_INTERVAL(37)
        AIE_LOOP_MIN_ITERATION_COUNT(7)
        for (int nb = 1; nb < 8; nb++) {
          aie::vector<float, 16> cur = silu_lut(aie::add(
              aie::load_v<16>(src + nb * 16), aie::load_v<16>(bias_lane[nb])));
          aie::accum<accfloat, 16> o;
          o.from_vector(aie::select(zero_f, prev, mk));
          aie::store_v(dst + (nb - 1) * 16, o.to_vector<bfloat16>());
          prev = cur;
        }
        aie::accum<accfloat, 16> o;
        o.from_vector(aie::select(zero_f, prev, mk));
        aie::store_v(dst + 7 * 16, o.to_vector<bfloat16>());
      }
    }
  }
  event1();
}

} // extern "C"
