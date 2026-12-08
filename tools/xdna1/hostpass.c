/* Host passes of the XDNA1 plan, native, in place on the bf16 arena (uint16 bit patterns).
 * All addressing is passed in by the caller (hostpass.py derives it from the plan); semantics are bit-exact with plan_exec.py.
 * Build: gcc -O3 -march=x86-64-v3 -ffp-contract=off -shared -fPIC hostpass.c -o libhostpass.so */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint16_t u16;
static inline float bf2f(u16 v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
static inline u16 f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (u16)(u >> 16); }

/* a stored map: data pixel (y, x) at element base + (o + y*wp + x)*pitch + c0, w stored channels */
typedef struct { long base, pitch, c0, o; int lvl, wp, w; } Map;
#define PIX(m, y, x) ((m).base + ((m).o + (long)(y) * (m).wp + (x)) * (m).pitch + (m).c0)

/* Parity planes of the stride-2 convs: E row k = padded row 2k+1 (= data row 2k), O' row k = padded row 2k (= data row 2k-1), k = 1..H/2; plane pixel x+1 (one zero pad
 * column each side, never written), plane pitch w, wpin = H + 2. avg: planes of the 2x2 average pool of the source (sum order ((a+b)+c)+d, times 0.25, rounded to bf16;
 * the last row and column of the pooled map are the conv's zero padding and are written as 0). */
void hp_planes(u16 *a, Map s, long E, long O, int wpin, int avg) {
    int H = s.lvl, w = s.w;
    for (int part = 0; part < 2; part++) {
        for (int k = part; k < H / 2 + part; k++) {
            int y = part == 0 ? 2 * k : 2 * k - 1;
            long dst = (part == 0 ? E : O) + (long)k * wpin * w;
            for (int x = 0; x < H; x++) {
                u16 *d = a + dst + (long)(x + 1) * w;
                if (!avg) {
                    memcpy(d, a + PIX(s, y, x), (size_t)w * 2);
                } else if (y >= H - 1 || x >= H - 1) {
                    memset(d, 0, (size_t)w * 2);
                } else {
                    const u16 *p00 = a + PIX(s, y, x), *p10 = a + PIX(s, y + 1, x), *p01 = a + PIX(s, y, x + 1), *p11 = a + PIX(s, y + 1, x + 1);
                    for (int c = 0; c < w; c++) d[c] = f2bf((((bf2f(p00[c]) + bf2f(p10[c])) + bf2f(p01[c])) + bf2f(p11[c])) * 0.25f);
                }
            }
        }
    }
}

/* layer 0's input: the HWC float32 image (3 channels) into 32-pitch planes; only the 3 real channels are written */
void hp_planes_img(u16 *a, const float *img, int H, long E, long O, int wpin, int w) {
    for (int part = 0; part < 2; part++)
        for (int k = part; k < H / 2 + part; k++) {
            int y = part == 0 ? 2 * k : 2 * k - 1;
            long dst = (part == 0 ? E : O) + (long)k * wpin * w;
            for (int x = 0; x < H; x++) {
                const float *p = img + ((long)y * H + x) * 3; u16 *d = a + dst + (long)(x + 1) * w;
                d[0] = f2bf(p[0]); d[1] = f2bf(p[1]); d[2] = f2bf(p[2]);
            }
        }
}

/* same, from an NCHW float32 image (Frigate's input layout), no transpose needed */
void hp_planes_img_chw(u16 *a, const float *img, int H, long E, long O, int wpin, int w) {
    long n = (long)H * H;
    for (int part = 0; part < 2; part++)
        for (int k = part; k < H / 2 + part; k++) {
            int y = part == 0 ? 2 * k : 2 * k - 1;
            long dst = (part == 0 ? E : O) + (long)k * wpin * w;
            for (int x = 0; x < H; x++) {
                const float *p = img + (long)y * H + x; u16 *d = a + dst + (long)(x + 1) * w;
                d[0] = f2bf(p[0]); d[1] = f2bf(p[n]); d[2] = f2bf(p[2 * n]);
            }
        }
}

/* destination channel i takes source stored channel cmap[i] (-1: zero): the dst slot's logical channels (duplicates for Add slots) looked up in the source */
static inline void store_px(u16 *a, Map d, int y, int x, const u16 *src, const int *cmap) {
    u16 *p = a + PIX(d, y, x);
    for (int i = 0; i < d.w; i++) p[i] = cmap[i] >= 0 ? src[cmap[i]] : 0;
}

/* 5x5 max-pool, stride 1, pad 2 (-inf outside); the max of bf16 values is exact. tmp: float scratch of lvl*lvl*s.w; s.w <= 2048 */
void hp_maxpool(u16 *a, Map s, Map d, const int *cmap, float *tmp) {
    int L = s.lvl, w = s.w; u16 res[2048]; float m[2048];
    for (int y = 0; y < L; y++)                                   /* horizontal pass into tmp */
        for (int x = 0; x < L; x++) {
            float *t = tmp + ((long)y * L + x) * w; int x0 = x - 2 < 0 ? 0 : x - 2, x1 = x + 2 >= L ? L - 1 : x + 2;
            const u16 *p = a + PIX(s, y, x0);
            for (int c = 0; c < w; c++) t[c] = bf2f(p[c]);
            for (int xx = x0 + 1; xx <= x1; xx++) { p = a + PIX(s, y, xx); for (int c = 0; c < w; c++) { float v = bf2f(p[c]); if (v > t[c]) t[c] = v; } }
        }
    for (int y = 0; y < L; y++)                                   /* vertical pass and store */
        for (int x = 0; x < L; x++) {
            int y0 = y - 2 < 0 ? 0 : y - 2, y1 = y + 2 >= L ? L - 1 : y + 2; const float *t = tmp + ((long)y0 * L + x) * w;
            for (int c = 0; c < w; c++) m[c] = t[c];
            for (int yy = y0 + 1; yy <= y1; yy++) { t = tmp + ((long)yy * L + x) * w; for (int c = 0; c < w; c++) if (t[c] > m[c]) m[c] = t[c]; }
            for (int c = 0; c < w; c++) res[c] = f2bf(m[c]);
            store_px(a, d, y, x, res, cmap);
        }
}

/* nearest 2x resize */
void hp_resize(u16 *a, Map s, Map d, const int *cmap) {
    for (int y = 0; y < d.lvl; y++)
        for (int x = 0; x < d.lvl; x++) store_px(a, d, y, x, a + PIX(s, y / 2, x / 2), cmap);
}

/* head readback: stored map -> NCHW float32, out[c][y][x] = stored channel lmap[c] */
void hp_unpack(const u16 *a, Map s, const int *lmap, int C, float *out) {
    long n = (long)s.lvl * s.lvl;
    for (int y = 0; y < s.lvl; y++)
        for (int x = 0; x < s.lvl; x++) {
            const u16 *p = a + PIX(s, y, x); long q = (long)y * s.lvl + x;
            for (int c = 0; c < C; c++) out[c * n + q] = lmap[c] >= 0 ? bf2f(p[lmap[c]]) : 0.0f;
        }
}
