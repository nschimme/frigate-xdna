import time, numpy as np
rng = np.random.default_rng(0)
def med(fn, n=200):
    t = []
    for _ in range(n):
        a = time.perf_counter(); fn(); t.append(time.perf_counter() - a)
    return np.median(t) * 1e6, np.percentile(t, 95) * 1e6
def bf16_bits(x):  # round-to-nearest-even f32 -> bf16 bit pattern (uint16)
    u = x.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
x = rng.random((1, 3, 320, 320), dtype=np.float32)               # Frigate: float32 NCHW
H = W = 320
# (a) f32 NCHW -> bf16 HWC
def conv_in():
    return bf16_bits(np.ascontiguousarray(x[0].transpose(1, 2, 0)))
# (b) same + layer-0 3x3/s2 im2col with zero pad, laid out as padded-width rows (160 x 162) x 32 (27 padded)
def im2col():
    hwc = np.ascontiguousarray(x[0].transpose(1, 2, 0))
    p = np.pad(hwc, ((1, 1), (1, 1), (0, 0)))
    cols = np.empty((160, 160, 27), np.float32)
    k = 0
    for dy in range(3):
        for dx in range(3):
            cols[:, :, k:k+3] = p[dy:dy+320:2, dx:dx+320:2, :]; k += 3
    out = np.zeros((160, 162, 32), np.uint16)
    out[:, 1:161, :27] = bf16_bits(cols)
    return out
# (c) head: raw logits cls [18, 2100], box DFL logits [64, 2100]; threshold-before-decode (OGX-style)
cls = rng.standard_normal((18, 2100)).astype(np.float32) * 1.5 - 4.0
box = rng.standard_normal((64, 2100)).astype(np.float32)
cls[3, [100, 500, 1200]] = 3.0
strides = np.concatenate([np.full(1600, 8), np.full(400, 16), np.full(100, 32)]).astype(np.float32)
gx = np.concatenate([np.tile(np.arange(s), s) for s in (40, 20, 10)]).astype(np.float32)
gy = np.concatenate([np.repeat(np.arange(s), s) for s in (40, 20, 10)]).astype(np.float32)
bins = np.arange(16, dtype=np.float32)
def head():
    best = cls.max(0); keep = np.nonzero(best > np.log(0.4 / 0.6))[0]   # logit threshold for score 0.4
    if keep.size == 0: return keep
    b = box[:, keep].reshape(4, 16, -1); b = np.exp(b - b.max(1, keepdims=True)); b /= b.sum(1, keepdims=True)
    d = (b * bins[None, :, None]).sum(1)                                   # 4 x n distances
    s = strides[keep]; ax = gx[keep] + 0.5; ay = gy[keep] + 0.5
    x1, y1, x2, y2 = (ax - d[0]) * s, (ay - d[1]) * s, (ax + d[2]) * s, (ay + d[3]) * s
    sc = 1 / (1 + np.exp(-best[keep]))
    return np.stack([x1, y1, x2, y2, sc, cls[:, keep].argmax(0)], 1)
for name, fn in (("NCHW f32 -> HWC bf16", conv_in), ("+ layer-0 3x3/s2 im2col to padded rows", im2col), ("head (threshold-before-decode)", head)):
    m, p95 = med(fn); print(f"{name:45s}: median {m:8.0f} us   p95 {p95:8.0f} us")
