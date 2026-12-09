/* Host passes of the XDNA1 plan, native, in place on the bf16 arena (uint16 bits).
 * All addressing is passed in by the caller (hostpass.py derives it from the plan);
 * semantics are bit-exact with plan_exec.py.
 * Build: `make build-hostpass` (release) or hostpass.build() (dev fallback)
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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

/* a stored map: data pixel (y, x) at element base + (o + y*wp + x)*pitch + c0, w stored channels */
typedef struct {
    long base, pitch, c0, o;
    int lvl, wp, w;
} Map;
#define PIX(m, y, x) ((m).base + ((m).o + (long)(y) * (m).wp + (x)) * (m).pitch + (m).c0)

/* Parity planes of the stride-2 convs: E row k = padded row 2k+1 (= data row 2k),
 * O' row k = padded row 2k (= data row 2k-1), k = 1..H_even/2; plane pixel x+1
 * (one zero pad column each side, never written), plane pitch w, wpin = H_even + 2.
 * Supports odd s.lvl == H_even - 1 (pixels >= s.lvl are written as 0).
 * avg: planes of the 2x2 average pool of the source (last row/col zero). */
void hp_planes(u16 *a, Map s, long E, long O, int wpin, int avg) {
    int H_even = wpin - 2;
    int H = s.lvl;
    int w = s.w;
    for (int part = 0; part < 2; part++) {
        for (int k = part; k < H_even / 2 + part; k++) {
            int y = part == 0 ? 2 * k : 2 * k - 1;
            long dst = (part == 0 ? E : O) + (long)k * wpin * w;
            for (int x = 0; x < H_even; x++) {
                u16 *d = a + dst + (long)(x + 1) * w;
                if (y >= H || x >= H) {
                    memset(d, 0, (size_t)w * 2);
                } else if (!avg) {
                    memcpy(d, a + PIX(s, y, x), (size_t)w * 2);
                } else if (y >= H - 1 || x >= H - 1) {
                    memset(d, 0, (size_t)w * 2);
                } else {
                    const u16 *p00 = a + PIX(s, y, x);
                    const u16 *p10 = a + PIX(s, y + 1, x);
                    const u16 *p01 = a + PIX(s, y, x + 1);
                    const u16 *p11 = a + PIX(s, y + 1, x + 1);
                    for (int c = 0; c < w; c++) {
                        float sum = ((bf2f(p00[c]) + bf2f(p10[c])) + bf2f(p01[c])) + bf2f(p11[c]);
                        d[c] = f2bf(sum * 0.25f);
                    }
                }
            }
        }
    }
}

/* layer 0's input: the HWC float32 image (3 channels) into 32-pitch planes */
void hp_planes_img(u16 *a, const float *img, int H, long E, long O, int wpin, int w) {
    for (int part = 0; part < 2; part++) {
        for (int k = part; k < H / 2 + part; k++) {
            int y = part == 0 ? 2 * k : 2 * k - 1;
            long dst = (part == 0 ? E : O) + (long)k * wpin * w;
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
        for (int k = part; k < H / 2 + part; k++) {
            int y = part == 0 ? 2 * k : 2 * k - 1;
            long dst = (part == 0 ? E : O) + (long)k * wpin * w;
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
        for (int k = part; k < H / 2 + part; k++) {
            int y = part == 0 ? 2 * k : 2 * k - 1;
            long dst = (part == 0 ? E : O) + (long)k * wpin * w;
            for (int x = 0; x < H; x++) {
                const float *p = img + (long)y * H + x;
                float v0 = p[0], v1 = p[n], v2 = p[2 * n];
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

/* destination channel i takes source stored channel cmap[i] (-1: zero) */
static inline void store_px(u16 *a, Map d, int y, int x, const u16 *src, const int *cmap) {
    u16 *p = a + PIX(d, y, x);
    for (int i = 0; i < d.w; i++) {
        p[i] = cmap[i] >= 0 ? src[cmap[i]] : 0;
    }
}

/* generalized separable max-pool (5x5 s1 p2 or 3x3 s2 p1; -inf outside). */
int hp_maxpool(u16 *a, Map s, Map d, const int *cmap, float *tmp, int k, int stride, int pad) {
    int Ls = s.lvl, Ld = d.lvl, w = s.w;
    u16 stack_res[2048];
    float stack_m[2048];
    u16 *res = w <= 2048 ? stack_res : (u16 *)malloc((size_t)w * sizeof(u16));
    float *m = w <= 2048 ? stack_m : (float *)malloc((size_t)w * sizeof(float));
    if (!res || !m) {
        if (w > 2048) {
            free(res);
            free(m);
        }
        return -2;
    }
    for (int y = 0; y < Ls; y++) {
        for (int ox = 0; ox < Ld; ox++) {
            float *t = tmp + ((long)y * Ld + ox) * w;
            int xc = ox * stride - pad;
            int x0 = xc < 0 ? 0 : xc;
            int x1 = xc + k - 1 >= Ls ? Ls - 1 : xc + k - 1;
            const u16 *p = a + PIX(s, y, x0);
            for (int c = 0; c < w; c++) {
                t[c] = bf2f(p[c]);
            }
            for (int xx = x0 + 1; xx <= x1; xx++) {
                p = a + PIX(s, y, xx);
                for (int c = 0; c < w; c++) {
                    float v = bf2f(p[c]);
                    if (v > t[c]) {
                        t[c] = v;
                    }
                }
            }
        }
    }
    for (int oy = 0; oy < Ld; oy++) {
        int yc = oy * stride - pad;
        int y0 = yc < 0 ? 0 : yc;
        int y1 = yc + k - 1 >= Ls ? Ls - 1 : yc + k - 1;
        for (int ox = 0; ox < Ld; ox++) {
            const float *t = tmp + ((long)y0 * Ld + ox) * w;
            for (int c = 0; c < w; c++) {
                m[c] = t[c];
            }
            for (int yy = y0 + 1; yy <= y1; yy++) {
                t = tmp + ((long)yy * Ld + ox) * w;
                for (int c = 0; c < w; c++) {
                    if (t[c] > m[c]) {
                        m[c] = t[c];
                    }
                }
            }
            for (int c = 0; c < w; c++) {
                res[c] = f2bf(m[c]);
            }
            store_px(a, d, oy, ox, res, cmap);
        }
    }
    if (res != stack_res) {
        free(res);
    }
    if (m != stack_m) {
        free(m);
    }
    return 0;
}

/* standalone 2x2 stride-1 average pool (ADown); d.lvl == s.lvl - 1 */
int hp_avgpool(u16 *a, Map s, Map d, const int *cmap) {
    int Ld = d.lvl, w = s.w;
    u16 stack_res[2048];
    u16 *res = w <= 2048 ? stack_res : (u16 *)malloc((size_t)w * sizeof(u16));
    if (!res) {
        return -2;
    }
    for (int y = 0; y < Ld; y++) {
        for (int x = 0; x < Ld; x++) {
            const u16 *p00 = a + PIX(s, y, x);
            const u16 *p10 = a + PIX(s, y + 1, x);
            const u16 *p01 = a + PIX(s, y, x + 1);
            const u16 *p11 = a + PIX(s, y + 1, x + 1);
            for (int c = 0; c < w; c++) {
                float sum = ((bf2f(p00[c]) + bf2f(p10[c])) + bf2f(p01[c])) + bf2f(p11[c]);
                res[c] = f2bf(sum * 0.25f);
            }
            store_px(a, d, y, x, res, cmap);
        }
    }
    if (res != stack_res) {
        free(res);
    }
    return 0;
}

/* nearest integer-factor resize */
void hp_resize(u16 *a, Map s, Map d, const int *cmap, int scale) {
    for (int y = 0; y < d.lvl; y++) {
        for (int x = 0; x < d.lvl; x++) {
            store_px(a, d, y, x, a + PIX(s, y / scale, x / scale), cmap);
        }
    }
}

/* slot copy */
void hp_copy(u16 *a, Map s, Map d, const int *cmap) {
    for (int y = 0; y < d.lvl; y++) {
        for (int x = 0; x < d.lvl; x++) {
            store_px(a, d, y, x, a + PIX(s, y, x), cmap);
        }
    }
}

/* head readback: stored map -> NCHW float32, out[c][y][x] = stored channel lmap[c] */
void hp_unpack(const u16 *a, Map s, const int *lmap, int C, float *out) {
    long n = (long)s.lvl * s.lvl;
    for (int y = 0; y < s.lvl; y++) {
        for (int x = 0; x < s.lvl; x++) {
            const u16 *p = a + PIX(s, y, x);
            long q = (long)y * s.lvl + x;
            for (int c = 0; c < C; c++) {
                out[c * n + q] = lmap[c] >= 0 ? bf2f(p[lmap[c]]) : 0.0f;
            }
        }
    }
}

typedef struct {
    int idx;
    int cls;
    double score;
    double x1, y1, x2, y2;
} DetCand;

static int cmp_cand(const void *pa, const void *pb) {
    const DetCand *a = (const DetCand *)pa;
    const DetCand *b = (const DetCand *)pb;
    if (a->score > b->score) {
        return -1;
    }
    if (a->score < b->score) {
        return 1;
    }
    return a->idx < b->idx ? -1 : (a->idx > b->idx ? 1 : 0);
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
    long total_anchors = 0;
    for (int s = 0; s < n_scales; s++) {
        total_anchors += (long)cls_maps[s].lvl * cls_maps[s].lvl;
    }
    double thr_d = (double)score_thr;
    double logit_thr = (thr_d > 0.0 && thr_d < 1.0)
        ? (-log(1.0 / thr_d - 1.0) - 1e-5)
        : (thr_d <= 0.0 ? -1e30 : 1e30);

    size_t cap = 64;
    size_t n_cand = 0;
    DetCand *cands = (DetCand *)malloc(cap * sizeof(DetCand));
    if (!cands) {
        return -2;
    }
    int anchor_idx = 0;
    for (int s = 0; s < n_scales; s++) {
        Map bm = box_maps[s];
        Map cm = cls_maps[s];
        const int *blm = box_lmaps + (long)s * box_ch;
        const int *clm = cls_lmaps + (long)s * num_classes;
        double stride = (double)strides[s];
        int L = cm.lvl;
        for (int y = 0; y < L; y++) {
            for (int x = 0; x < L; x++) {
                const u16 *pc = a + PIX(cm, y, x);
                const u16 *pb = a + PIX(bm, y, x);
                int nonfin = 0;
                double best_logit = -1e30;
                int best_cls = 0;
                for (int c = 0; c < num_classes; c++) {
                    u16 bits = pc[clm[c]];
                    nonfin |= ((bits & 0x7f80u) == 0x7f80u);
                    double v = (double)bf2f(bits);
                    if (c == 0 || v > best_logit) {
                        best_logit = v;
                        best_cls = c;
                    }
                }
                for (int i = 0; i < box_ch; i++) {
                    u16 bits = pb[blm[i]];
                    nonfin |= ((bits & 0x7f80u) == 0x7f80u);
                }
                if (nonfin) {
                    free(cands);
                    return -1;
                }
                if (best_logit > logit_thr) {
                    double score = 1.0 / (1.0 + exp(-best_logit));
                    if (score > thr_d) {
                        double dist[4];
                        for (int k = 0; k < 4; k++) {
                            const int *klm = blm + k * reg_max;
                            double vals[64];
                            double mx = -1e30;
                            for (int j = 0; j < reg_max; j++) {
                                double v = (double)bf2f(pb[klm[j]]);
                                vals[j] = v;
                                if (v > mx) {
                                    mx = v;
                                }
                            }
                            double se = 0.0, sw = 0.0;
                            for (int j = 0; j < reg_max; j++) {
                                double e = exp(vals[j] - mx);
                                se += e;
                                sw += (double)j * e;
                            }
                            dist[k] = sw / se;
                        }
                        if (n_cand == cap) {
                            cap *= 2;
                            DetCand *nc = (DetCand *)realloc(cands, cap * sizeof(DetCand));
                            if (!nc) {
                                free(cands);
                                return -2;
                            }
                            cands = nc;
                        }
                        DetCand *cd = &cands[n_cand++];
                        cd->idx = anchor_idx;
                        cd->cls = best_cls;
                        cd->score = score;
                        cd->x1 = ((double)x + 0.5 - dist[0]) * stride;
                        cd->y1 = ((double)y + 0.5 - dist[1]) * stride;
                        cd->x2 = ((double)x + 0.5 + dist[2]) * stride;
                        cd->y2 = ((double)y + 0.5 + dist[3]) * stride;
                    }
                }
                anchor_idx++;
            }
        }
    }
    (void)total_anchors;
    if (n_cand > 1) {
        qsort(cands, n_cand, sizeof(DetCand), cmp_cand);
    }
    unsigned char *sup = (unsigned char *)calloc(n_cand ? n_cand : 1, 1);
    if (!sup) {
        free(cands);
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
        for (size_t j = i + 1; j < n_cand; j++) {
            if (sup[j] || cands[j].cls != ca->cls) {
                continue;
            }
            const DetCand *cb = &cands[j];
            double xx1 = ca->x1 > cb->x1 ? ca->x1 : cb->x1;
            double yy1 = ca->y1 > cb->y1 ? ca->y1 : cb->y1;
            double xx2 = ca->x2 < cb->x2 ? ca->x2 : cb->x2;
            double yy2 = ca->y2 < cb->y2 ? ca->y2 : cb->y2;
            double iw = xx2 > xx1 ? xx2 - xx1 : 0.0;
            double ih = yy2 > yy1 ? yy2 - yy1 : 0.0;
            double inter = iw * ih;
            double area_b = (cb->x2 - cb->x1) * (cb->y2 - cb->y1);
            double iou = inter / (area_a + area_b - inter + 1e-9);
            if (iou > (double)nms_iou) {
                sup[j] = 1;
            }
        }
    }
    free(sup);
    free(cands);
    return 0;
}
