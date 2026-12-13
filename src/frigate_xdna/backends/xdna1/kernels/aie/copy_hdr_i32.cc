//===- copy_hdr_i32.cc ------------------------------------------*- C++ -*-===//
// Copy a 512 x int32 (32x32 bf16) segment header tile from the B FIFO to L1.
//===----------------------------------------------------------------------===//

#define NOCPP

#include <aie_api/aie.hpp>
#include <stdint.h>

extern "C" {

void copy_hdr_i32(const bfloat16 *__restrict src, int32_t *__restrict dst) {
  const int32_t *__restrict s = (const int32_t *)src;
  for (int i = 0; i < 32; i++)
    aie::store_v(dst + i * 16, aie::load_v<16>(s + i * 16));
}

} // extern "C"
