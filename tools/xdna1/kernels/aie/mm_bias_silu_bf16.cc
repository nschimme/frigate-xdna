//===- mm_bias_silu_bf16.cc -------------------------------------*- C++ -*-===//
// Fused GEMM epilogue for XDNA1 (AIE2): f32 accumulator tile + bias row (read from the extra B tile) ->
// SiLU (table tanh, as in mm_activation_epilogue.cc) -> bf16, same micro-tile order in and out.
// Derived from mlir-aie aie_kernels/transformer/mm_activation_epilogue.cc
// (Copyright (C) 2026 Advanced Micro Devices, Inc., SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception).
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

extern "C" {

// acc: rows x 32 f32 in 4x4 micro-tile order (what the AIE2 bf16 matmul leaves); btile: the 32x32 bf16 bias tile in
// the matmul's B micro-tile order (row 0 = bias; element bias[c] sits at (c / 4) * 32 + c % 4); out: rows x 32 bf16 in
// the same micro-tile order as acc. rows is a multiple of 4.
void mm_bias_silu_bf16(const float *__restrict acc,
                       const bfloat16 *__restrict btile,
                       bfloat16 *__restrict out, int32_t rows, int32_t mode) {
  event0();
  aie::set_rounding(aie::rounding_mode::conv_even); // as the stock epilogue's build does (set_rounding_conv_even)
  alignas(32) float bias_lane[8][16];
  for (int nb = 0; nb < 8; nb++)
    for (int l = 0; l < 16; l++)
      bias_lane[nb][l] = (float)btile[nb * 32 + (l & 3)];
  aie::vector<float, 16> bv[8];
  for (int nb = 0; nb < 8; nb++)
    bv[nb] = aie::load_v<16>(bias_lane[nb]);
  const int groups = rows * 32 / 128; // 8 micro-tiles (16 elements) per group
  if (mode == 0) { // identity: bias + bf16 (head logits)
    for (int g = 0; g < groups; g++)
      chess_prepare_for_pipelining chess_loop_range(2, ) {
#pragma unroll
        for (int nb = 0; nb < 8; nb++) {
          aie::vector<float, 16> x = aie::add(aie::load_v<16>(acc + (g * 8 + nb) * 16), bv[nb]);
          aie::accum<accfloat, 16> o;
          o.from_vector(x);
          aie::store_v(out + (g * 8 + nb) * 16, o.to_vector<bfloat16>());
        }
      }
  } else {
    for (int g = 0; g < groups; g++)
      chess_prepare_for_pipelining chess_loop_range(2, ) {
#pragma unroll
        for (int nb = 0; nb < 8; nb++) {
          aie::vector<float, 16> x = aie::add(aie::load_v<16>(acc + (g * 8 + nb) * 16), bv[nb]);
          aie::vector<float, 16> y = silu_lut(x);
          aie::accum<accfloat, 16> o;
          o.from_vector(y);
          aie::store_v(out + (g * 8 + nb) * 16, o.to_vector<bfloat16>());
        }
      }
  }
  event1();
}

} // extern "C"
