//===- mm_dx_bf16.cc --------------------------------------------*- C++ -*-===//
// Fused dx-window bf16->f32 matmul kernels for XDNA1 (AIE2).
// Derived from mlir-aie aie_kernels/linalg/mm_aie2.h
// (Copyright (C) 2025-2026 Advanced Micro Devices, Inc.,
//  SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception).
// Modified for frigate-xdna (XDNA1 backend):
//   - mm_dx_bf16:  1 tap  (dx = 0)
//   - mm_dx2_bf16: 2 taps (dx = 0, 1) fused in acc registers
//   - mm_dx3_bf16: 3 taps (dx = 0, 1, 2) fused in acc registers
// Licence text: licenses/Apache-2.0-with-LLVM-exception.txt
//===----------------------------------------------------------------------===//

#define NOCPP
#define OPT_PERF_ENABLED

#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>
#include <stdint.h>

#ifndef DIM_M
#define DIM_M 64
#endif

#ifndef DIM_K
#define DIM_K 32
#endif

#ifndef DIM_N
#define DIM_N 32
#endif

#ifndef STRIP
#define STRIP (DIM_M + 4)
#endif

#if !defined(BUILD_MM_DX1) && !defined(BUILD_MM_DX2) && !defined(BUILD_MM_DX3)
#define BUILD_MM_DX1 1
#define BUILD_MM_DX2 1
#define BUILD_MM_DX3 1
#endif

template <int NDX>
static inline void matmul_dx_fused(const bfloat16 *__restrict pA,
                                   const bfloat16 *__restrict pB0,
                                   const bfloat16 *__restrict pB1,
                                   const bfloat16 *__restrict pB2,
                                   float *__restrict pC,
                                   int32_t zero_init) {
  constexpr unsigned r = 4;
  constexpr unsigned s = 8;
  constexpr unsigned t = 4;
  constexpr unsigned rowA = DIM_M / r;
  constexpr unsigned colA = DIM_K / s;
  constexpr unsigned colB = DIM_N / t;
  constexpr unsigned a_k_stride = STRIP * s;

  static_assert(NDX >= 1 && NDX <= 3);
  static_assert(DIM_M % (2 * r) == 0);
  static_assert(DIM_K == 32);
  static_assert(DIM_N % (4 * t) == 0);
  static_assert(STRIP >= DIM_M + 4);

  using MMUL = aie::mmul<r, s, t, bfloat16, bfloat16, accfloat>;

  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(rowA / 2)
  for (unsigned z = 0; z < rowA; z += 2) {
    float *__restrict pC1 = pC + (z * colB) * MMUL::size_C;
    float *__restrict pC2 = pC + ((z + 1) * colB) * MMUL::size_C;

    for (unsigned j = 0; j < colB; j += 4)
      AIE_LOOP_FLATTEN {
        const bfloat16 *__restrict pAk = pA + (z * r) * s;
        const bfloat16 *__restrict pB0k = pB0 + j * MMUL::size_B;
        const bfloat16 *__restrict pB1k = pB1 + j * MMUL::size_B;
        const bfloat16 *__restrict pB2k = pB2 + j * MMUL::size_B;

        MMUL C00, C01, C02, C03;
        MMUL C10, C11, C12, C13;

        if (zero_init) {
          auto zv = aie::zeros<float, MMUL::size_C>();
          C00 = MMUL(zv);
          C01 = MMUL(zv);
          C02 = MMUL(zv);
          C03 = MMUL(zv);
          C10 = MMUL(zv);
          C11 = MMUL(zv);
          C12 = MMUL(zv);
          C13 = MMUL(zv);
        } else {
          C00 = MMUL(aie::load_v<MMUL::size_C>(pC1));
          C01 = MMUL(aie::load_v<MMUL::size_C>(pC1 + MMUL::size_C));
          C02 = MMUL(aie::load_v<MMUL::size_C>(pC1 + 2 * MMUL::size_C));
          C03 = MMUL(aie::load_v<MMUL::size_C>(pC1 + 3 * MMUL::size_C));

          C10 = MMUL(aie::load_v<MMUL::size_C>(pC2));
          C11 = MMUL(aie::load_v<MMUL::size_C>(pC2 + MMUL::size_C));
          C12 = MMUL(aie::load_v<MMUL::size_C>(pC2 + 2 * MMUL::size_C));
          C13 = MMUL(aie::load_v<MMUL::size_C>(pC2 + 3 * MMUL::size_C));
        }

        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_MIN_ITERATION_COUNT(4)
        for (unsigned i = 0; i < colA; ++i) {
          aie::vector<bfloat16, MMUL::size_A> V0 =
              aie::load_v<MMUL::size_A>(pAk);
          aie::vector<bfloat16, MMUL::size_A> V1 =
              aie::load_v<MMUL::size_A>(pAk + MMUL::size_A);
          aie::vector<bfloat16, MMUL::size_A> V2;
          if constexpr (NDX >= 2) {
            V2 = aie::load_v<MMUL::size_A>(pAk + 2 * MMUL::size_A);
          }
          pAk += a_k_stride;

          auto mac_tap = [&](const bfloat16 *__restrict &pBk,
                             const aie::vector<bfloat16, MMUL::size_A> &A0,
                             const aie::vector<bfloat16, MMUL::size_A> &A1)
                             [[gnu::always_inline]] {
                               auto B0 = aie::load_v<MMUL::size_B>(pBk);
                               auto B1 =
                                   aie::load_v<MMUL::size_B>(pBk + MMUL::size_B);
                               auto B2 = aie::load_v<MMUL::size_B>(
                                   pBk + 2 * MMUL::size_B);
                               auto B3 = aie::load_v<MMUL::size_B>(
                                   pBk + 3 * MMUL::size_B);
                               pBk += MMUL::size_B * colB;
                               C00.mac(A0, B0);
                               C01.mac(A0, B1);
                               C02.mac(A0, B2);
                               C03.mac(A0, B3);
                               C10.mac(A1, B0);
                               C11.mac(A1, B1);
                               C12.mac(A1, B2);
                               C13.mac(A1, B3);
                             };

          mac_tap(pB0k, V0, V1);
          if constexpr (NDX >= 2) {
            mac_tap(pB1k, aie::shuffle_down_fill(V0, V1, s),
                    aie::shuffle_down_fill(V1, V2, s));
          }
          if constexpr (NDX >= 3) {
            mac_tap(pB2k, aie::shuffle_down_fill(V0, V1, 2 * s),
                    aie::shuffle_down_fill(V1, V2, 2 * s));
          }
        }

        aie::store_v(pC1, C00.template to_vector<float>());
        pC1 += MMUL::size_C;
        aie::store_v(pC1, C01.template to_vector<float>());
        pC1 += MMUL::size_C;
        aie::store_v(pC1, C02.template to_vector<float>());
        pC1 += MMUL::size_C;
        aie::store_v(pC1, C03.template to_vector<float>());
        pC1 += MMUL::size_C;

        aie::store_v(pC2, C10.template to_vector<float>());
        pC2 += MMUL::size_C;
        aie::store_v(pC2, C11.template to_vector<float>());
        pC2 += MMUL::size_C;
        aie::store_v(pC2, C12.template to_vector<float>());
        pC2 += MMUL::size_C;
        aie::store_v(pC2, C13.template to_vector<float>());
        pC2 += MMUL::size_C;
      }
  }
}

extern "C" {

#ifdef BUILD_MM_DX1
void mm_dx_bf16(const bfloat16 *__restrict pA, const bfloat16 *__restrict pB,
                float *__restrict pC, int32_t zero_init) {
  event0();
  matmul_dx_fused<1>(pA, pB, pB, pB, pC, zero_init);
  event1();
}
#endif

#ifdef BUILD_MM_DX2
void mm_dx2_bf16(const bfloat16 *__restrict pA, const bfloat16 *__restrict pB0,
                 const bfloat16 *__restrict pB1, float *__restrict pC,
                 int32_t zero_init) {
  event0();
  matmul_dx_fused<2>(pA, pB0, pB1, pB0, pC, zero_init);
  event1();
}
#endif

#ifdef BUILD_MM_DX3
void mm_dx3_bf16(const bfloat16 *__restrict pA, const bfloat16 *__restrict pB0,
                 const bfloat16 *__restrict pB1, const bfloat16 *__restrict pB2,
                 float *__restrict pC, int32_t zero_init) {
  event0();
  matmul_dx_fused<3>(pA, pB0, pB1, pB2, pC, zero_init);
  event1();
}
#endif

} // extern "C"
