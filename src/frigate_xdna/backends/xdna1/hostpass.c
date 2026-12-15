/* Host passes of the XDNA1 plan, native, in place on the bf16 arena (uint16 bits).
 * All addressing is passed in by the caller (hostpass.py derives it from the plan);
 * semantics are bit-exact with plan_exec.py.
 * Build: `make build-hostpass` (release) or hostpass.build() (dev fallback)
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

typedef uint16_t u16;
static inline float bf2f(u16 v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static inline u16 f2bf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (u16)(u >> 16);
}
static inline int is_nonfinite_f32(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (u & 0x7f800000u) == 0x7f800000u;
}
#if defined(__AVX2__)
static inline __m256 bf16x8_to_f32x8(__m128i v) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
}
static inline __m128i f32x8_to_bf16x8(__m256 f) {
    __m256i u = _mm256_castps_si256(f);
    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    __m256i rounded = _mm256_add_epi32(_mm256_add_epi32(u, _mm256_set1_epi32(0x7fff)), lsb);
    __m256i hi = _mm256_srli_epi32(rounded, 16);
    return _mm_packus_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1));
}
#endif

/* a stored NC32HW map: [c_chunk][pixel][32]; pixel (y, x) of chunk cb starts at
 * base + ((c0 / 32 + cb) * pix + o + y * wp + x) * 32, with w stored channels */
typedef struct {
    long base;
    long pix;
    long c0;
    long o;
    int lvl;
    int wp;
    int w;
} Map;
#define PIX32(m, cb, y, x) \
    ((m).base + (((m).c0 / 32 + (long)(cb)) * (m).pix + (m).o + (long)(y) * (m).wp + (x)) * 32)
#define PIXCH(m, ch, y, x) (PIX32(m, (ch) >> 5, y, x) + ((ch) & 31))

static inline void avg2x2_32(
    const u16 *p00, const u16 *p10, const u16 *p01, const u16 *p11, u16 *dst
) {
#if defined(__AVX2__)
    const __m256 q = _mm256_set1_ps(0.25f);
    for (int c = 0; c < 32; c += 8) {
        __m256 f00 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(p00 + c)));
        __m256 f10 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(p10 + c)));
        __m256 f01 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(p01 + c)));
        __m256 f11 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(p11 + c)));
        __m256 s0 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(f00, f10), f01), f11);
        _mm_storeu_si128((__m128i *)(dst + c), f32x8_to_bf16x8(_mm256_mul_ps(s0, q)));
    }
#else
    for (int c = 0; c < 32; c++) {
        float sum = ((bf2f(p00[c]) + bf2f(p10[c])) + bf2f(p01[c])) + bf2f(p11[c]);
        dst[c] = f2bf(sum * 0.25f);
    }
#endif
}

static inline void avg2x2_n(
    const u16 *p00, const u16 *p10, const u16 *p01, const u16 *p11, u16 *dst, int cw
) {
    for (int c = 0; c < cw; c++) {
        float sum = ((bf2f(p00[c]) + bf2f(p10[c])) + bf2f(p01[c])) + bf2f(p11[c]);
        dst[c] = f2bf(sum * 0.25f);
    }
}

typedef struct {
    Map s;
    int cb;
    int y;
    long dst;
    int H_even;
    int cw;
    int avg;
} PlaneRow;

static void planes_avg_row_32(
    const u16 *a, Map s, int cb, int y, u16 *dst_r, int H_even
) {
    const u16 *src_r0 = a + PIX32(s, cb, y, 0);
    const u16 *src_r1 = a + PIX32(s, cb, y + 1, 0);
    int x_lim = s.lvl > 1 ? s.lvl - 1 : 0;
#if defined(__AVX2__)
    if (x_lim > 0) {
        const __m256 q = _mm256_set1_ps(0.25f);
        __m256 f00_0 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(src_r0 + 0)));
        __m256 f00_1 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(src_r0 + 8)));
        __m256 f00_2 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(src_r0 + 16)));
        __m256 f00_3 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(src_r0 + 24)));
        __m256 f10_0 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(src_r1 + 0)));
        __m256 f10_1 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(src_r1 + 8)));
        __m256 f10_2 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(src_r1 + 16)));
        __m256 f10_3 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(src_r1 + 24)));
        for (int x = 0; x < x_lim; x++) {
            const u16 *p01 = src_r0 + (long)(x + 1) * 32;
            const u16 *p11 = src_r1 + (long)(x + 1) * 32;
            u16 *d = dst_r + (long)x * 32;
            __m256 f01_0 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(p01 + 0)));
            __m256 f01_1 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(p01 + 8)));
            __m256 f01_2 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(p01 + 16)));
            __m256 f01_3 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(p01 + 24)));
            __m256 f11_0 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(p11 + 0)));
            __m256 f11_1 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(p11 + 8)));
            __m256 f11_2 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(p11 + 16)));
            __m256 f11_3 = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(p11 + 24)));
            __m256 s0 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(f00_0, f10_0), f01_0), f11_0);
            __m256 s1 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(f00_1, f10_1), f01_1), f11_1);
            __m256 s2 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(f00_2, f10_2), f01_2), f11_2);
            __m256 s3 = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(f00_3, f10_3), f01_3), f11_3);
            _mm_storeu_si128((__m128i *)(d + 0), f32x8_to_bf16x8(_mm256_mul_ps(s0, q)));
            _mm_storeu_si128((__m128i *)(d + 8), f32x8_to_bf16x8(_mm256_mul_ps(s1, q)));
            _mm_storeu_si128((__m128i *)(d + 16), f32x8_to_bf16x8(_mm256_mul_ps(s2, q)));
            _mm_storeu_si128((__m128i *)(d + 24), f32x8_to_bf16x8(_mm256_mul_ps(s3, q)));
            f00_0 = f01_0;
            f00_1 = f01_1;
            f00_2 = f01_2;
            f00_3 = f01_3;
            f10_0 = f11_0;
            f10_1 = f11_1;
            f10_2 = f11_2;
            f10_3 = f11_3;
        }
    }
#else
    for (int x = 0; x < x_lim; x++) {
        const u16 *p00 = src_r0 + (long)x * 32;
        const u16 *p10 = src_r1 + (long)x * 32;
        avg2x2_32(p00, p10, p00 + 32, p10 + 32, dst_r + (long)x * 32);
    }
#endif
    if (H_even > x_lim) {
        memset(dst_r + (long)x_lim * 32, 0, (size_t)(H_even - x_lim) * 64);
    }
}

static void planes_avg_cb_32(
    u16 *a, Map s, int cb, long e_cb, long o_cb, int H_even, int wpin
) {
    int H = s.lvl;
    for (int y = 0; y < H_even; y++) {
        long base_p = (y & 1) == 0 ? e_cb : o_cb;
        int k = (y + 1) >> 1;
        u16 *dst_r = a + base_p + (long)k * wpin * 32 + 32;
        if (y >= H - 1) {
            memset(dst_r, 0, (size_t)H_even * 64);
        } else {
            planes_avg_row_32(a, s, cb, y, dst_r, H_even);
        }
    }
}

static void planes_row_generic(u16 *a, PlaneRow pr) {
    int H = pr.s.lvl;
    for (int x = 0; x < pr.H_even; x++) {
        u16 *d = a + pr.dst + (long)(x + 1) * 32;
        if (pr.y >= H || x >= H) {
            memset(d, 0, (size_t)pr.cw * 2);
            continue;
        }
        if (!pr.avg) {
            memcpy(d, a + PIX32(pr.s, pr.cb, pr.y, x), (size_t)pr.cw * 2);
            continue;
        }
        if (pr.y >= H - 1 || x >= H - 1) {
            memset(d, 0, (size_t)pr.cw * 2);
            continue;
        }
        avg2x2_n(
            a + PIX32(pr.s, pr.cb, pr.y, x),
            a + PIX32(pr.s, pr.cb, pr.y + 1, x),
            a + PIX32(pr.s, pr.cb, pr.y, x + 1),
            a + PIX32(pr.s, pr.cb, pr.y + 1, x + 1),
            d,
            pr.cw
        );
    }
}

static void planes_row(u16 *a, PlaneRow pr) {
    int H = pr.s.lvl;
    if (!pr.avg && pr.y < H && pr.cw == 32 && H == pr.H_even) {
        memcpy(a + pr.dst + 32, a + PIX32(pr.s, pr.cb, pr.y, 0), (size_t)H * 64);
        return;
    }
    if (pr.avg && pr.cw == 32) {
        if (pr.y >= H - 1) {
            memset(a + pr.dst + 32, 0, (size_t)pr.H_even * 64);
            return;
        }
        planes_avg_row_32(a, pr.s, pr.cb, pr.y, a + pr.dst + 32, pr.H_even);
        return;
    }
    planes_row_generic(a, pr);
}

static void planes_part(
    u16 *a, PlaneRow pr, long base_p, int part, int wpin
) {
    int k_end = pr.H_even / 2 + part;
    for (int k = part; k < k_end; k++) {
        pr.y = part == 0 ? 2 * k : 2 * k - 1;
        pr.dst = base_p + (long)k * wpin * 32;
        planes_row(a, pr);
    }
}

/* Parity planes of the stride-2 convs: [c_chunk][pixel][32] for both E and O'.
 * E row k = padded row 2k+1 (= data row 2k), O' row k = padded row 2k (= data row 2k-1),
 * k = 1..H_even/2; plane pixel x+1 (one zero pad column each side), wpin = H_even + 2.
 * Supports odd s.lvl == H_even - 1 (pixels >= s.lvl are written as 0).
 * avg: planes of the 2x2 average pool of the source (last row/col zero). */
void hp_planes(u16 *a, Map s, long E, long O, long plane_pix, int wpin, int avg) {
    int H_even = wpin - 2;
    int nc = (s.w + 31) / 32;
    PlaneRow pr;
    pr.s = s;
    pr.H_even = H_even;
    pr.avg = avg;
    pr.y = 0;
    pr.dst = 0;
    for (int cb = 0; cb < nc; cb++) {
        int rem = s.w - cb * 32;
        pr.cb = cb;
        pr.cw = rem < 32 ? rem : 32;
        long e_cb = E + (long)cb * plane_pix * 32;
        long o_cb = O + (long)cb * plane_pix * 32;
        if (avg && pr.cw == 32) {
            planes_avg_cb_32(a, s, cb, e_cb, o_cb, H_even, wpin);
        } else {
            planes_part(a, pr, e_cb, 0, wpin);
            planes_part(a, pr, o_cb, 1, wpin);
        }
    }
}

/* layer 0's input: the HWC float32 image (3 channels) into 32-pitch planes */
void hp_planes_img(u16 *a, const float *img, int H, long E, long O, int wpin, int w) {
    for (int part = 0; part < 2; part++) {
        long base_p = part == 0 ? E : O;
        for (int k = part; k < H / 2 + part; k++) {
            int y = part == 0 ? 2 * k : 2 * k - 1;
            long dst = base_p + (long)k * wpin * w;
            for (int x = 0; x < H; x++) {
                const float *p = img + ((long)y * H + x) * 3;
                u16 *d = a + dst + (long)(x + 1) * w;
                d[0] = f2bf(p[0]);
                d[1] = f2bf(p[1]);
                d[2] = f2bf(p[2]);
            }
        }
    }
}

/* same, from an NCHW float32 image (Frigate's input layout), no transpose needed */
void hp_planes_img_chw(u16 *a, const float *img, int H, long E, long O, int wpin, int w) {
    long n = (long)H * H;
    for (int part = 0; part < 2; part++) {
        long base_p = part == 0 ? E : O;
        for (int k = part; k < H / 2 + part; k++) {
            int y = part == 0 ? 2 * k : 2 * k - 1;
            long dst = base_p + (long)k * wpin * w;
            for (int x = 0; x < H; x++) {
                const float *p = img + (long)y * H + x;
                u16 *d = a + dst + (long)(x + 1) * w;
                d[0] = f2bf(p[0]);
                d[1] = f2bf(p[n]);
                d[2] = f2bf(p[2 * n]);
            }
        }
    }
}

/* same as hp_planes_img_chw, also checks all 3*H*H floats for NaN/Inf. Returns 0 or -1. */
int hp_planes_img_chw_checked(u16 *a, const float *img, int H, long E, long O, int wpin, int w) {
    long n = (long)H * H;
    int bad = 0;
    for (int part = 0; part < 2; part++) {
        long base_p = part == 0 ? E : O;
        for (int k = part; k < H / 2 + part; k++) {
            int y = part == 0 ? 2 * k : 2 * k - 1;
            long dst = base_p + (long)k * wpin * w;
            for (int x = 0; x < H; x++) {
                const float *p = img + (long)y * H + x;
                float v0 = p[0];
                float v1 = p[n];
                float v2 = p[2 * n];
                bad |= is_nonfinite_f32(v0) | is_nonfinite_f32(v1) | is_nonfinite_f32(v2);
                u16 *d = a + dst + (long)(x + 1) * w;
                d[0] = f2bf(v0);
                d[1] = f2bf(v1);
                d[2] = f2bf(v2);
            }
        }
    }
    return bad ? -1 : 0;
}

static void im2col_img_pixel(
    u16 *d, const float *img, int H, int oy, int ox, int pitch
) {
    int k = 0;
    for (int dy = 0; dy < 3; dy++) {
        int iy = 2 * oy + dy - 1;
        for (int dx = 0; dx < 3; dx++) {
            int ix = 2 * ox + dx - 1;
            if (iy >= 0 && iy < H && ix >= 0 && ix < H) {
                const float *p = img + ((long)iy * H + ix) * 3;
                d[k] = f2bf(p[0]);
                d[k + 1] = f2bf(p[1]);
                d[k + 2] = f2bf(p[2]);
            } else {
                d[k] = 0;
                d[k + 1] = 0;
                d[k + 2] = 0;
            }
            k += 3;
        }
    }
    for (int z = 27; z < pitch; z++) {
        d[z] = 0;
    }
}

/* layer 0 RGB 3x3 stride-2 pad-1 im2col directly into a 'shr' region (pitch 32) */
void hp_im2col_img(u16 *a, const float *img, int H, long base, long o, int wp, int pitch) {
    int Ho = H / 2;
    for (int oy = 0; oy < Ho; oy++) {
        for (int ox = 0; ox < Ho; ox++) {
            u16 *d = a + base + (o + (long)oy * wp + ox) * pitch;
            im2col_img_pixel(d, img, H, oy, ox, pitch);
        }
    }
}

typedef struct {
    const float *r;
    const float *g;
    const float *b;
    int H;
} RgbSrc;

typedef struct {
    u16 *r;
    u16 *g;
    u16 *b;
} RgbRow;

typedef struct {
    long base;
    long o;
    int wp;
    int pitch;
} Im2ColDst;

static int convert_plane_row_f32_bf16(
    const float *src, int n, u16 *dst, int check_nan
) {
    int x = 0;
    int bad = 0;
#if defined(__AVX2__)
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i nonfin = _mm256_setzero_si256();
    for (; x + 8 <= n; x += 8) {
        __m256 v = _mm256_loadu_ps(src + x);
        if (check_nan) {
            __m256i masked = _mm256_and_si256(_mm256_castps_si256(v), exp_mask);
            nonfin = _mm256_or_si256(nonfin, _mm256_cmpeq_epi32(masked, exp_mask));
        }
        _mm_storeu_si128((__m128i *)(dst + x), f32x8_to_bf16x8(v));
    }
    if (check_nan && !_mm256_testz_si256(nonfin, nonfin)) {
        bad = 1;
    }
#endif
    for (; x < n; x++) {
        float v = src[x];
        if (check_nan) {
            bad |= is_nonfinite_f32(v);
        }
        dst[x] = f2bf(v);
    }
    return bad;
}

static int convert_rgb_row(RgbSrc src, int iy, RgbRow dst, int check_nan) {
    long off = (long)iy * src.H;
    int bad = convert_plane_row_f32_bf16(src.r + off, src.H, dst.r, check_nan);
    bad |= convert_plane_row_f32_bf16(src.g + off, src.H, dst.g, check_nan);
    bad |= convert_plane_row_f32_bf16(src.b + off, src.H, dst.b, check_nan);
    return bad;
}

static void im2col_pack_border_px(
    u16 *d, const u16 *const r[3], const u16 *const g[3], const u16 *const b[3], int pitch
) {
    /* ox == 0: left border ix == -1 is 0. */
    d[0] = 0; d[1] = 0; d[2] = 0;
    d[3] = r[0][0]; d[4] = g[0][0]; d[5] = b[0][0];
    d[6] = r[0][1]; d[7] = g[0][1]; d[8] = b[0][1];
    d[9] = 0; d[10] = 0; d[11] = 0;
    d[12] = r[1][0]; d[13] = g[1][0]; d[14] = b[1][0];
    d[15] = r[1][1]; d[16] = g[1][1]; d[17] = b[1][1];
    d[18] = 0; d[19] = 0; d[20] = 0;
    d[21] = r[2][0]; d[22] = g[2][0]; d[23] = b[2][0];
    d[24] = r[2][1]; d[25] = g[2][1]; d[26] = b[2][1];
    for (int z = 27; z < pitch; z++) {
        d[z] = 0;
    }
}

static void im2col_pack_row(
    u16 *d_row, const u16 *const r[3], const u16 *const g[3], const u16 *const b[3],
    int Ho, int pitch
) {
    im2col_pack_border_px(d_row, r, g, b, pitch);
    for (int ox = 1; ox < Ho; ox++) {
        int ix = 2 * ox - 1;
        u16 *d = d_row + (long)ox * pitch;
        d[0] = r[0][ix];     d[1] = g[0][ix];     d[2] = b[0][ix];
        d[3] = r[0][ix + 1]; d[4] = g[0][ix + 1]; d[5] = b[0][ix + 1];
        d[6] = r[0][ix + 2]; d[7] = g[0][ix + 2]; d[8] = b[0][ix + 2];
        d[9] = r[1][ix];     d[10] = g[1][ix];    d[11] = b[1][ix];
        d[12] = r[1][ix + 1]; d[13] = g[1][ix + 1]; d[14] = b[1][ix + 1];
        d[15] = r[1][ix + 2]; d[16] = g[1][ix + 2]; d[17] = b[1][ix + 2];
        d[18] = r[2][ix];    d[19] = g[2][ix];    d[20] = b[2][ix];
        d[21] = r[2][ix + 1]; d[22] = g[2][ix + 1]; d[23] = b[2][ix + 1];
        d[24] = r[2][ix + 2]; d[25] = g[2][ix + 2]; d[26] = b[2][ix + 2];
        for (int z = 27; z < pitch; z++) {
            d[z] = 0;
        }
    }
}

static int im2col_img_chw_pack(
    u16 *a, const float *img, int H, Im2ColDst dst, int check_nan
) {
    int Ho = H / 2;
    if (Ho == 0) {
        return 0;
    }
    long n = (long)H * H;
    RgbSrc src = {img, img + n, img + 2 * n, H};
    u16 stack_rows[10 * 1024];
    u16 *row_mem = H <= 1024 ? stack_rows : malloc((size_t)H * 10 * sizeof(u16));
    if (!row_mem) {
        return -2;
    }
    u16 *zero_row = row_mem;
    memset(zero_row, 0, (size_t)H * sizeof(u16));
    u16 *rbuf[3] = {row_mem + H, row_mem + 2 * H, row_mem + 3 * H};
    u16 *gbuf[3] = {row_mem + 4 * H, row_mem + 5 * H, row_mem + 6 * H};
    u16 *bbuf[3] = {row_mem + 7 * H, row_mem + 8 * H, row_mem + 9 * H};

    RgbRow row0 = {rbuf[0], gbuf[0], bbuf[0]};
    RgbRow row1 = {rbuf[1], gbuf[1], bbuf[1]};
    int bad = convert_rgb_row(src, 0, row0, check_nan);
    bad |= convert_rgb_row(src, 1, row1, check_nan);

    for (int oy = 0; oy < Ho; oy++) {
        const u16 *r[3];
        const u16 *g[3];
        const u16 *b[3];
        if (oy == 0) {
            r[0] = zero_row; g[0] = zero_row; b[0] = zero_row;
            r[1] = rbuf[0];  g[1] = gbuf[0];  b[1] = bbuf[0];
            r[2] = rbuf[1];  g[2] = gbuf[1];  b[2] = bbuf[1];
        } else {
            int cur = 2 * oy - 1;
            int s0 = cur % 3;
            int s1 = (cur + 1) % 3;
            int s2 = (cur + 2) % 3;
            RgbRow dst1 = {rbuf[s1], gbuf[s1], bbuf[s1]};
            RgbRow dst2 = {rbuf[s2], gbuf[s2], bbuf[s2]};
            bad |= convert_rgb_row(src, cur + 1, dst1, check_nan);
            bad |= convert_rgb_row(src, cur + 2, dst2, check_nan);
            r[0] = rbuf[s0]; g[0] = gbuf[s0]; b[0] = bbuf[s0];
            r[1] = rbuf[s1]; g[1] = gbuf[s1]; b[1] = bbuf[s1];
            r[2] = rbuf[s2]; g[2] = gbuf[s2]; b[2] = bbuf[s2];
        }
        im2col_pack_row(
            a + dst.base + (dst.o + (long)oy * dst.wp) * dst.pitch, r, g, b, Ho, dst.pitch
        );
    }
    if (check_nan && (H & 1)) {
        bad |= convert_rgb_row(src, H - 1, row0, 1);
    }
    if (row_mem != stack_rows) {
        free(row_mem);
    }
    return bad ? -1 : 0;
}

int hp_im2col_img_chw(u16 *a, const float *img, int H, long base, long o, int wp, int pitch) {
    Im2ColDst dst = {base, o, wp, pitch};
    return im2col_img_chw_pack(a, img, H, dst, 0);
}

int hp_im2col_img_chw_checked(u16 *a, const float *img, int H, long base, long o, int wp, int pitch) {
    if (H < 2) {
        long total = 3L * H * H;
        for (long i = 0; i < total; i++) {
            if (is_nonfinite_f32(img[i])) {
                return -1;
            }
        }
    }
    Im2ColDst dst = {base, o, wp, pitch};
    return im2col_img_chw_pack(a, img, H, dst, 1);
}

/* dst channel i takes source stored channel cmap[i] (-1: zero) */
static inline void store_px(u16 *a, Map d, int y, int x, const u16 *src, const int *cmap) {
    for (int i = 0; i < d.w; i++) {
        a[PIXCH(d, i, y, x)] = cmap[i] >= 0 ? src[cmap[i]] : 0;
    }
}

/* dst channel i takes src channel i for every i */
static inline int identity_cmap(const int *cmap, int w) {
    for (int i = 0; i < w; i++) {
        if (cmap[i] != i) {
            return 0;
        }
    }
    return 1;
}

/* In NC32HW, slot elements span contiguous [c0/32 .. (c0+w+31)/32) chunks; two
 * maps are non-interfering whenever their element ranges are disjoint. */
static inline int map_copy_safe(Map s, Map d, int w) {
    long nc = (w + 31) / 32;
    long slo = s.base + (s.c0 / 32) * s.pix * 32;
    long shi = slo + nc * s.pix * 32;
    long dlo = d.base + (d.c0 / 32) * d.pix * 32;
    long dhi = dlo + nc * d.pix * 32;
    return shi <= dlo || dhi <= slo;
}

/* one pass may copy per-chunk 32-bf16 vectors directly when w is a multiple of 32,
 * channel offsets are 32-aligned, cmap is identity, and maps are disjoint. */
static inline int copy_fast(Map s, Map d, const int *cmap) {
    return d.w > 0 && (d.w & 31) == 0 && (s.c0 & 31) == 0 && (d.c0 & 31) == 0
        && identity_cmap(cmap, d.w) && map_copy_safe(s, d, d.w);
}

typedef struct {
    int k;
    int stride;
    int pad;
} PoolSpec;

typedef struct {
    float *m;
    u16 *res;
} PoolScratch;

static inline void pool_window(
    int idx, PoolSpec ps, int lim, int *lo, int *hi
) {
    int c = idx * ps.stride - ps.pad;
    int hi_v = c + ps.k - 1;
    *lo = c < 0 ? 0 : c;
    *hi = hi_v >= lim ? lim - 1 : hi_v;
}

static inline void maxpool_h_px32(
    const u16 *a, Map s, int cb, int y, int x0, int x1, float *t
) {
    const u16 *p = a + PIX32(s, cb, y, x0);
#if defined(__AVX2__)
    for (int c = 0; c < 32; c += 8) {
        _mm256_storeu_ps(t + c, bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(p + c))));
    }
    for (int xx = x0 + 1; xx <= x1; xx++) {
        p = a + PIX32(s, cb, y, xx);
        for (int c = 0; c < 32; c += 8) {
            __m256 v = bf16x8_to_f32x8(_mm_loadu_si128((const __m128i *)(p + c)));
            __m256 cur = _mm256_loadu_ps(t + c);
            __m256 gt = _mm256_cmp_ps(v, cur, _CMP_GT_OQ);
            _mm256_storeu_ps(t + c, _mm256_blendv_ps(cur, v, gt));
        }
    }
#else
    for (int c = 0; c < 32; c++) {
        t[c] = bf2f(p[c]);
    }
    for (int xx = x0 + 1; xx <= x1; xx++) {
        p = a + PIX32(s, cb, y, xx);
        for (int c = 0; c < 32; c++) {
            float v = bf2f(p[c]);
            if (v > t[c]) {
                t[c] = v;
            }
        }
    }
#endif
}

static inline void maxpool_v_px32(
    const float *tmp, int Ld, int ox, int y0, int y1, u16 *dst
) {
    const float *t = tmp + ((long)y0 * Ld + ox) * 32;
#if defined(__AVX2__)
    __m256 m0 = _mm256_loadu_ps(t);
    __m256 m1 = _mm256_loadu_ps(t + 8);
    __m256 m2 = _mm256_loadu_ps(t + 16);
    __m256 m3 = _mm256_loadu_ps(t + 24);
    for (int yy = y0 + 1; yy <= y1; yy++) {
        t = tmp + ((long)yy * Ld + ox) * 32;
        __m256 v0 = _mm256_loadu_ps(t);
        __m256 v1 = _mm256_loadu_ps(t + 8);
        __m256 v2 = _mm256_loadu_ps(t + 16);
        __m256 v3 = _mm256_loadu_ps(t + 24);
        m0 = _mm256_blendv_ps(m0, v0, _mm256_cmp_ps(v0, m0, _CMP_GT_OQ));
        m1 = _mm256_blendv_ps(m1, v1, _mm256_cmp_ps(v1, m1, _CMP_GT_OQ));
        m2 = _mm256_blendv_ps(m2, v2, _mm256_cmp_ps(v2, m2, _CMP_GT_OQ));
        m3 = _mm256_blendv_ps(m3, v3, _mm256_cmp_ps(v3, m3, _CMP_GT_OQ));
    }
    _mm_storeu_si128((__m128i *)(dst + 0), f32x8_to_bf16x8(m0));
    _mm_storeu_si128((__m128i *)(dst + 8), f32x8_to_bf16x8(m1));
    _mm_storeu_si128((__m128i *)(dst + 16), f32x8_to_bf16x8(m2));
    _mm_storeu_si128((__m128i *)(dst + 24), f32x8_to_bf16x8(m3));
#else
    float m32[32];
    u16 res32[32];
    for (int c = 0; c < 32; c++) {
        m32[c] = t[c];
    }
    for (int yy = y0 + 1; yy <= y1; yy++) {
        t = tmp + ((long)yy * Ld + ox) * 32;
        for (int c = 0; c < 32; c++) {
            if (t[c] > m32[c]) {
                m32[c] = t[c];
            }
        }
    }
    for (int c = 0; c < 32; c++) {
        res32[c] = f2bf(m32[c]);
    }
    memcpy(dst, res32, 64);
#endif
}

static void maxpool_fast_chunk(
    u16 *a, Map s, Map d, int cb, float *tmp, PoolSpec ps
) {
    int Ls = s.lvl;
    int Ld = d.lvl;
    for (int y = 0; y < Ls; y++) {
        for (int ox = 0; ox < Ld; ox++) {
            int x0 = 0;
            int x1 = 0;
            pool_window(ox, ps, Ls, &x0, &x1);
            maxpool_h_px32(a, s, cb, y, x0, x1, tmp + ((long)y * Ld + ox) * 32);
        }
    }
    for (int oy = 0; oy < Ld; oy++) {
        int y0 = 0;
        int y1 = 0;
        pool_window(oy, ps, Ls, &y0, &y1);
        for (int ox = 0; ox < Ld; ox++) {
            maxpool_v_px32(tmp, Ld, ox, y0, y1, a + PIX32(d, cb, oy, ox));
        }
    }
}

static void maxpool_h_generic(
    const u16 *a, Map s, int y, int x0, int x1, int w, float *t
) {
    for (int c = 0; c < w; c++) {
        t[c] = bf2f(a[PIXCH(s, c, y, x0)]);
    }
    for (int xx = x0 + 1; xx <= x1; xx++) {
        for (int c = 0; c < w; c++) {
            float v = bf2f(a[PIXCH(s, c, y, xx)]);
            if (v > t[c]) {
                t[c] = v;
            }
        }
    }
}

static void maxpool_v_generic(
    const float *tmp, int Ld, int ox, int y0, int y1, int w, PoolScratch sc
) {
    const float *t = tmp + ((long)y0 * Ld + ox) * w;
    for (int c = 0; c < w; c++) {
        sc.m[c] = t[c];
    }
    for (int yy = y0 + 1; yy <= y1; yy++) {
        t = tmp + ((long)yy * Ld + ox) * w;
        for (int c = 0; c < w; c++) {
            if (t[c] > sc.m[c]) {
                sc.m[c] = t[c];
            }
        }
    }
    for (int c = 0; c < w; c++) {
        sc.res[c] = f2bf(sc.m[c]);
    }
}

static void maxpool_generic(
    u16 *a, Map s, Map d, const int *cmap, float *tmp, PoolScratch sc, PoolSpec ps
) {
    int Ls = s.lvl;
    int Ld = d.lvl;
    int w = s.w;
    for (int y = 0; y < Ls; y++) {
        for (int ox = 0; ox < Ld; ox++) {
            int x0 = 0;
            int x1 = 0;
            pool_window(ox, ps, Ls, &x0, &x1);
            maxpool_h_generic(a, s, y, x0, x1, w, tmp + ((long)y * Ld + ox) * w);
        }
    }
    for (int oy = 0; oy < Ld; oy++) {
        int y0 = 0;
        int y1 = 0;
        pool_window(oy, ps, Ls, &y0, &y1);
        for (int ox = 0; ox < Ld; ox++) {
            maxpool_v_generic(tmp, Ld, ox, y0, y1, w, sc);
            store_px(a, d, oy, ox, sc.res, cmap);
        }
    }
}

/* generalized separable max-pool (5x5 s1 p2 or 3x3 s2 p1; -inf outside). */
int hp_maxpool(u16 *a, Map s, Map d, const int *cmap, float *tmp, int k, int stride, int pad) {
    PoolSpec ps = {k, stride, pad};
    if (copy_fast(s, d, cmap)) {
        int nc = d.w / 32; /* the width copy_fast checked */
        for (int cb = 0; cb < nc; cb++) {
            maxpool_fast_chunk(a, s, d, cb, tmp, ps);
        }
        return 0;
    }
    int w = s.w;
    u16 stack_res[2048];
    float stack_m[2048];
    u16 *res = w <= 2048 ? stack_res : malloc((size_t)w * sizeof(u16));
    float *m = w <= 2048 ? stack_m : malloc((size_t)w * sizeof(float));
    if (!res || !m) {
        if (w > 2048) {
            free(res);
            free(m);
        }
        return -2;
    }
    PoolScratch sc = {m, res};
    maxpool_generic(a, s, d, cmap, tmp, sc, ps);
    if (res != stack_res) {
        free(res);
    }
    if (m != stack_m) {
        free(m);
    }
    return 0;
}

static void avgpool_fast(u16 *a, Map s, Map d) {
    int Ld = d.lvl;
    int nc = d.w / 32; /* the width copy_fast checked */
    for (int cb = 0; cb < nc; cb++) {
        for (int y = 0; y < Ld; y++) {
            for (int x = 0; x < Ld; x++) {
                avg2x2_32(
                    a + PIX32(s, cb, y, x),
                    a + PIX32(s, cb, y + 1, x),
                    a + PIX32(s, cb, y, x + 1),
                    a + PIX32(s, cb, y + 1, x + 1),
                    a + PIX32(d, cb, y, x)
                );
            }
        }
    }
}

static void avgpool_generic_px(
    u16 *a, Map s, Map d, const int *cmap, u16 *res, int y, int x
) {
    int w = s.w;
    for (int c = 0; c < w; c++) {
        float p00 = bf2f(a[PIXCH(s, c, y, x)]);
        float p10 = bf2f(a[PIXCH(s, c, y + 1, x)]);
        float p01 = bf2f(a[PIXCH(s, c, y, x + 1)]);
        float p11 = bf2f(a[PIXCH(s, c, y + 1, x + 1)]);
        float sum = ((p00 + p10) + p01) + p11;
        res[c] = f2bf(sum * 0.25f);
    }
    store_px(a, d, y, x, res, cmap);
}

/* standalone 2x2 stride-1 average pool (ADown); d.lvl == s.lvl - 1 */
int hp_avgpool(u16 *a, Map s, Map d, const int *cmap) {
    if (copy_fast(s, d, cmap)) {
        avgpool_fast(a, s, d);
        return 0;
    }
    int Ld = d.lvl;
    int w = s.w;
    u16 stack_res[2048];
    u16 *res = w <= 2048 ? stack_res : malloc((size_t)w * sizeof(u16));
    if (!res) {
        return -2;
    }
    for (int y = 0; y < Ld; y++) {
        for (int x = 0; x < Ld; x++) {
            avgpool_generic_px(a, s, d, cmap, res, y, x);
        }
    }
    if (res != stack_res) {
        free(res);
    }
    return 0;
}

typedef struct {
    Map s;
    Map d;
    const int *cmap;
    int scale;
} ResizeCtx;

static void resize_fast(u16 *a, Map s, Map d, int scale) {
    int nc = d.w / 32;
    for (int cb = 0; cb < nc; cb++) {
        for (int y = 0; y < d.lvl; y++) {
            for (int x = 0; x < d.lvl; x++) {
                memcpy(a + PIX32(d, cb, y, x), a + PIX32(s, cb, y / scale, x / scale), 64);
            }
        }
    }
}

static void resize_generic_px(
    u16 *a, const ResizeCtx *rc, u16 *res, int y, int x
) {
    int sy = y / rc->scale;
    int sx = x / rc->scale;
    for (int i = 0; i < rc->d.w; i++) {
        int ch = rc->cmap[i];
        res[i] = ch >= 0 ? a[PIXCH(rc->s, ch, sy, sx)] : 0;
    }
    for (int i = 0; i < rc->d.w; i++) {
        a[PIXCH(rc->d, i, y, x)] = res[i];
    }
}

typedef struct {
    int shift;
    int valid_w;
    int off;
    int lo_n;
    int base_cb_s;
    int scale;
} ShiftSpec;

static int shifted_cmap(
    const int *cmap, int d_w, int s_w, int *shift_out, int *valid_out
) {
    if (d_w <= 0 || cmap[0] < 0) {
        return 0;
    }
    int shift = cmap[0];
    int valid = 0;
    while (valid < d_w && cmap[valid] >= 0) {
        if (cmap[valid] != shift + valid) {
            return 0;
        }
        valid++;
    }
    for (int j = valid; j < d_w; j++) {
        if (cmap[j] != -1) {
            return 0;
        }
    }
    if (shift + valid > s_w) {
        return 0;
    }
    *shift_out = shift;
    *valid_out = valid;
    return 1;
}

static inline int ranges_disjoint_shifted(Map s, Map d, int shift, int valid_w) {
    long slo = s.base + ((s.c0 + shift) / 32) * s.pix * 32;
    long shi = s.base + ((s.c0 + shift + valid_w + 31) / 32) * s.pix * 32;
    long dlo = d.base + (d.c0 / 32) * d.pix * 32;
    long dhi = dlo + ((long)(d.w + 31) / 32) * d.pix * 32;
    return dhi <= slo || shi <= dlo;
}

static inline void copy_shifted_px(
    const u16 *src0, const u16 *src1, u16 *dst, int off, int n0, int n1, int cw
) {
    if (n0 > 0) {
        memcpy(dst, src0 + off, (size_t)n0 * 2);
    }
    if (n1 > 0) {
        memcpy(dst + n0, src1, (size_t)n1 * 2);
    }
    if (cw < 32) {
        memset(dst + cw, 0, (size_t)(32 - cw) * 2);
    }
}

static void resize_shifted_row(
    u16 *dst, const u16 *src0, const u16 *src1, int s_lvl, ShiftSpec ss, int cw
) {
    int n0 = cw < ss.lo_n ? cw : ss.lo_n;
    int n1 = cw > ss.lo_n ? cw - ss.lo_n : 0;
    if (ss.scale == 1) {
        for (int sx = 0; sx < s_lvl; sx++) {
            const u16 *p1 = src1 ? src1 + (long)sx * 32 : NULL;
            copy_shifted_px(
                src0 + (long)sx * 32, p1, dst + (long)sx * 32, ss.off, n0, n1, cw
            );
        }
        return;
    }
    u16 px[32];
    for (int sx = 0; sx < s_lvl; sx++) {
        const u16 *p1 = src1 ? src1 + (long)sx * 32 : NULL;
        copy_shifted_px(src0 + (long)sx * 32, p1, px, ss.off, n0, n1, cw);
        u16 *out = dst + (long)sx * ss.scale * 32;
        for (int rx = 0; rx < ss.scale; rx++) {
            memcpy(out + (long)rx * 32, px, 64);
        }
    }
}

static void resize_shifted_chunk(u16 *a, Map s, Map d, int cb_d, ShiftSpec ss) {
    int rem = ss.valid_w - cb_d * 32;
    int cw = rem <= 0 ? 0 : (rem < 32 ? rem : 32);
    if (cw == 0) {
        for (int dy = 0; dy < d.lvl; dy++) {
            memset(a + PIX32(d, cb_d, dy, 0), 0, (size_t)d.lvl * 64);
        }
        return;
    }
    int cb_s = ss.base_cb_s + cb_d;
    if (ss.off == 0 && cw == 32 && ss.scale == 1) {
        for (int sy = 0; sy < s.lvl; sy++) {
            memcpy(a + PIX32(d, cb_d, sy, 0), a + PIX32(s, cb_s, sy, 0), (size_t)d.lvl * 64);
        }
        return;
    }
    int has_hi = cw > ss.lo_n;
    for (int sy = 0; sy < s.lvl; sy++) {
        u16 *dst0 = a + PIX32(d, cb_d, sy * ss.scale, 0);
        const u16 *src0 = a + PIX32(s, cb_s, sy, 0);
        const u16 *src1 = has_hi ? a + PIX32(s, cb_s + 1, sy, 0) : NULL;
        resize_shifted_row(dst0, src0, src1, s.lvl, ss, cw);
        for (int ry = 1; ry < ss.scale; ry++) {
            memcpy(a + PIX32(d, cb_d, sy * ss.scale + ry, 0), dst0, (size_t)d.lvl * 64);
        }
    }
}

static int resize_shifted_fast(u16 *a, Map s, Map d, const int *cmap, int scale) {
    if (d.w <= 0 || (d.w & 31) != 0 || (s.c0 & 31) != 0 || (d.c0 & 31) != 0) {
        return 0;
    }
    if (scale < 1 || d.lvl != s.lvl * scale) {
        return 0;
    }
    int shift = 0;
    int valid_w = 0;
    if (!shifted_cmap(cmap, d.w, s.w, &shift, &valid_w)) {
        return 0;
    }
    if (!ranges_disjoint_shifted(s, d, shift, valid_w)) {
        return 0;
    }
    ShiftSpec ss = {shift, valid_w, shift & 31, 32 - (shift & 31), shift >> 5, scale};
    int nc = d.w / 32;
    for (int cb_d = 0; cb_d < nc; cb_d++) {
        resize_shifted_chunk(a, s, d, cb_d, ss);
    }
    return 1;
}

/* nearest integer-factor resize */
int hp_resize(u16 *a, Map s, Map d, const int *cmap, int scale) {
    if (copy_fast(s, d, cmap)) {
        resize_fast(a, s, d, scale);
        return 0;
    }
    if (resize_shifted_fast(a, s, d, cmap, scale)) {
        return 0;
    }
    u16 stack_res[2048];
    u16 *res = d.w <= 2048 ? stack_res : malloc((size_t)d.w * sizeof(u16));
    if (!res) {
        return -2;
    }
    ResizeCtx rc = {s, d, cmap, scale};
    for (int y = 0; y < d.lvl; y++) {
        for (int x = 0; x < d.lvl; x++) {
            resize_generic_px(a, &rc, res, y, x);
        }
    }
    if (res != stack_res) {
        free(res);
    }
    return 0;
}

/* slot copy */
int hp_copy(u16 *a, Map s, Map d, const int *cmap) {
    return hp_resize(a, s, d, cmap, 1);
}

/* head readback: stored NC32HW map -> NCHW float32, out[c][y][x] = stored channel lmap[c] */
void hp_unpack(const u16 *a, Map s, const int *lmap, int C, float *out) {
    long n = (long)s.lvl * s.lvl;
    for (int y = 0; y < s.lvl; y++) {
        for (int x = 0; x < s.lvl; x++) {
            long q = (long)y * s.lvl + x;
            long pix_off = (s.o + (long)y * s.wp + x) * 32;
            const u16 *base = a + s.base + (s.c0 / 32) * s.pix * 32 + pix_off;
            for (int c = 0; c < C; c++) {
                int si = lmap[c];
                out[c * n + q] = si >= 0
                    ? bf2f(base[(long)(si >> 5) * s.pix * 32 + (si & 31)])
                    : 0.0f;
            }
        }
    }
}

typedef struct {
    int idx;
    int cls;
    double score;
    double x1;
    double y1;
    double x2;
    double y2;
} DetCand;

typedef struct {
    DetCand *data;
    size_t len;
    size_t cap;
} CandVec;

typedef struct {
    const long *cls_off;
    const long *box_off;
    int num_classes;
    int reg_max;
    double stride;
    double logit_thr;
    double thr_d;
} DflCtx;

typedef struct {
    int x;
    int y;
    int idx;
} AnchorPos;

static int cmp_cand(const void *pa, const void *pb) {
    const DetCand *a = pa;
    const DetCand *b = pb;
    if (a->score > b->score) {
        return -1;
    }
    if (a->score < b->score) {
        return 1;
    }
    return a->idx < b->idx ? -1 : (a->idx > b->idx ? 1 : 0);
}

static int candvec_push(CandVec *cv, DetCand cand) {
    if (cv->len == cv->cap) {
        size_t new_cap = cv->cap * 2;
        DetCand *nc = realloc(cv->data, new_cap * sizeof(DetCand));
        if (!nc) {
            return -2;
        }
        cv->data = nc;
        cv->cap = new_cap;
    }
    cv->data[cv->len++] = cand;
    return 0;
}

static void build_chan_offsets(
    const int *lmap, int count, long chunk_stride, long *out_off
) {
    for (int i = 0; i < count; i++) {
        int si = lmap[i];
        out_off[i] = (long)(si >> 5) * chunk_stride + (si & 31);
    }
}

static int scan_anchor_logits(
    const u16 *pc, const u16 *pb, const DflCtx *ctx,
    float *best_logit_out, int *best_cls_out
) {
    int nonfin = 0;
    float best_logit = -1e30f;
    int best_cls = 0;
    for (int c = 0; c < ctx->num_classes; c++) {
        u16 bits = pc[ctx->cls_off[c]];
        nonfin |= ((bits & 0x7f80u) == 0x7f80u);
        float v = bf2f(bits);
        if (c == 0 || v > best_logit) {
            best_logit = v;
            best_cls = c;
        }
    }
    int box_ch = 4 * ctx->reg_max;
    for (int i = 0; i < box_ch; i++) {
        u16 bits = pb[ctx->box_off[i]];
        nonfin |= ((bits & 0x7f80u) == 0x7f80u);
    }
    *best_logit_out = best_logit;
    *best_cls_out = best_cls;
    return nonfin ? -1 : 0;
}

static double decode_dfl_side(const u16 *pb, const long *koff, int reg_max) {
    double vals[64];
    double mx = -1e30;
    for (int j = 0; j < reg_max; j++) {
        double v = (double)bf2f(pb[koff[j]]);
        vals[j] = v;
        if (v > mx) {
            mx = v;
        }
    }
    double se = 0.0;
    double sw = 0.0;
    for (int j = 0; j < reg_max; j++) {
        double e = exp(vals[j] - mx);
        se += e;
        sw += (double)j * e;
    }
    return sw / se;
}

static int decode_anchor_box(
    const u16 *pb, const DflCtx *ctx, AnchorPos pos,
    int best_cls, double score, CandVec *cv
) {
    double dist[4];
    for (int k = 0; k < 4; k++) {
        dist[k] = decode_dfl_side(
            pb, ctx->box_off + k * ctx->reg_max, ctx->reg_max
        );
    }
    DetCand cand;
    cand.idx = pos.idx;
    cand.cls = best_cls;
    cand.score = score;
    cand.x1 = ((double)pos.x + 0.5 - dist[0]) * ctx->stride;
    cand.y1 = ((double)pos.y + 0.5 - dist[1]) * ctx->stride;
    cand.x2 = ((double)pos.x + 0.5 + dist[2]) * ctx->stride;
    cand.y2 = ((double)pos.y + 0.5 + dist[3]) * ctx->stride;
    return candvec_push(cv, cand);
}

static int process_dfl_anchor(
    const u16 *pc, const u16 *pb, const DflCtx *ctx, AnchorPos pos, CandVec *cv
) {
    float best_logit = 0.0f;
    int best_cls = 0;
    if (scan_anchor_logits(pc, pb, ctx, &best_logit, &best_cls) < 0) {
        return -1;
    }
    if ((double)best_logit <= ctx->logit_thr) {
        return 0;
    }
    double score = 1.0 / (1.0 + exp(-(double)best_logit));
    if (score <= ctx->thr_d) {
        return 0;
    }
    return decode_anchor_box(pb, ctx, pos, best_cls, score, cv);
}

static int scan_dfl_scale(
    const u16 *a, Map cm, Map bm, const DflCtx *ctx, int *anchor_idx, CandVec *cv
) {
    int L = cm.lvl;
    long cs_c = cm.pix * 32;
    long cs_b = bm.pix * 32;
    const u16 *c_base = a + cm.base + (cm.c0 / 32) * cs_c;
    const u16 *b_base = a + bm.base + (bm.c0 / 32) * cs_b;
    for (int y = 0; y < L; y++) {
        long row_c = (cm.o + (long)y * cm.wp) * 32;
        long row_b = (bm.o + (long)y * bm.wp) * 32;
        for (int x = 0; x < L; x++) {
            const u16 *pc = c_base + row_c + (long)x * 32;
            const u16 *pb = b_base + row_b + (long)x * 32;
            AnchorPos pos = {x, y, *anchor_idx};
            int rc = process_dfl_anchor(pc, pb, ctx, pos, cv);
            if (rc < 0) {
                return rc;
            }
            (*anchor_idx)++;
        }
    }
    return 0;
}

static inline double dmax(double a, double b) {
    return a > b ? a : b;
}

static inline double dmin(double a, double b) {
    return a < b ? a : b;
}

static double cand_iou(const DetCand *ca, const DetCand *cb, double area_a) {
    double xx1 = dmax(ca->x1, cb->x1);
    double yy1 = dmax(ca->y1, cb->y1);
    double xx2 = dmin(ca->x2, cb->x2);
    double yy2 = dmin(ca->y2, cb->y2);
    double iw = xx2 > xx1 ? xx2 - xx1 : 0.0;
    double ih = yy2 > yy1 ? yy2 - yy1 : 0.0;
    double inter = iw * ih;
    double area_b = (cb->x2 - cb->x1) * (cb->y2 - cb->y1);
    return inter / (area_a + area_b - inter + 1e-9);
}

static void suppress_overlapping(
    const DetCand *cands, size_t n_cand, size_t i, double area_a,
    double nms_iou, unsigned char *sup
) {
    const DetCand *ca = &cands[i];
    for (size_t j = i + 1; j < n_cand; j++) {
        if (sup[j] || cands[j].cls != ca->cls) {
            continue;
        }
        if (cand_iou(ca, &cands[j], area_a) > nms_iou) {
            sup[j] = 1;
        }
    }
}

static int nms_and_write(
    const DetCand *cands, size_t n_cand, float img_w, float img_h,
    float nms_iou, int max_det, float *out_det
) {
    unsigned char *sup = calloc(n_cand ? n_cand : 1, 1);
    if (!sup) {
        return -2;
    }
    int kept = 0;
    for (size_t i = 0; i < n_cand && kept < max_det; i++) {
        if (sup[i]) {
            continue;
        }
        const DetCand *ca = &cands[i];
        float *row = out_det + (long)kept * 6;
        row[0] = (float)ca->cls;
        row[1] = (float)ca->score;
        row[2] = (float)(ca->y1 / (double)img_h);
        row[3] = (float)(ca->x1 / (double)img_w);
        row[4] = (float)(ca->y2 / (double)img_h);
        row[5] = (float)(ca->x2 / (double)img_w);
        kept++;
        double area_a = (ca->x2 - ca->x1) * (ca->y2 - ca->y1);
        suppress_overlapping(cands, n_cand, i, area_a, (double)nms_iou, sup);
    }
    free(sup);
    return 0;
}

static double compute_logit_thr(double thr_d) {
    if (thr_d > 0.0 && thr_d < 1.0) {
        return -log(1.0 / thr_d - 1.0) - 1e-5;
    }
    return thr_d <= 0.0 ? -1e30 : 1e30;
}

/* Threshold-before-decode DFL head + class-aware NMS directly from NPU bf16 arena.
 * box_lmaps: n_scales * (4 * reg_max) indices; cls_lmaps: n_scales * num_classes indices.
 * Returns 0 on success, -1 if any head logit is NaN/Inf (a device fault, not a client
 * error), -2 on allocation failure, -3 on arguments outside the supported range
 * (reg_max 1..64, positive class/anchor counts). */
int hp_decode_dfl_heads(
    const u16 *a,
    const Map *box_maps,
    const Map *cls_maps,
    const int *box_lmaps,
    const int *cls_lmaps,
    const float *strides,
    int n_scales,
    int reg_max,
    int num_classes,
    float img_w,
    float img_h,
    float score_thr,
    float nms_iou,
    int max_det,
    float *out_det
) {
    if (reg_max < 1 || reg_max > 64 || num_classes < 1 || n_scales < 1 || max_det < 1) {
        return -3;
    }
    memset(out_det, 0, (size_t)max_det * 6 * sizeof(float));
    int box_ch = 4 * reg_max;
    double thr_d = (double)score_thr;
    double logit_thr = compute_logit_thr(thr_d);

    CandVec cv;
    cv.cap = 64;
    cv.len = 0;
    cv.data = malloc(cv.cap * sizeof(DetCand));
    if (!cv.data) {
        return -2;
    }
    long stack_off[1024];
    size_t need_off = (size_t)num_classes + (size_t)box_ch;
    long *scale_off = need_off <= 1024 ? stack_off : malloc(need_off * sizeof(long));
    if (!scale_off) {
        free(cv.data);
        return -2;
    }
    long *cls_off = scale_off;
    long *box_off = scale_off + num_classes;
    DflCtx ctx = {cls_off, box_off, num_classes, reg_max, 0.0, logit_thr, thr_d};
    int anchor_idx = 0;
    int rc = 0;
    for (int s = 0; s < n_scales; s++) {
        build_chan_offsets(cls_lmaps + (long)s * num_classes, num_classes, cls_maps[s].pix * 32, cls_off);
        build_chan_offsets(box_lmaps + (long)s * box_ch, box_ch, box_maps[s].pix * 32, box_off);
        ctx.stride = (double)strides[s];
        rc = scan_dfl_scale(
            a, cls_maps[s], box_maps[s], &ctx, &anchor_idx, &cv
        );
        if (rc < 0) {
            break;
        }
    }
    if (scale_off != stack_off) {
        free(scale_off);
    }
    if (rc < 0) {
        free(cv.data);
        return rc;
    }
    if (cv.len > 1) {
        qsort(cv.data, cv.len, sizeof(DetCand), cmp_cand);
    }
    rc = nms_and_write(cv.data, cv.len, img_w, img_h, nms_iou, max_det, out_det);
    free(cv.data);
    return rc;
}
