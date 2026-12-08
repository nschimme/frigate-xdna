"""CPU executor of a plan: runs the whole model in numpy reading and writing ONE flat arena exactly as the hardware would, through the plan's own address walks
(plan.a_walks / plan.c_walks), packed weights (stored -> logical maps, duplicated Add rows, R-splits), the epilogue (bias + table SiLU + bf16 + border mask), host passes
(parity planes with the fused 2x2 AvgPool, max-pool, nearest resize) and layer 0. fp32 mode (no bf16 anywhere, exact SiLU) isolates plan/addressing bugs from rounding."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan, plan_model

strided = np.lib.stride_tricks.as_strided


class Exec:
    def __init__(self, P, model, fp32=False):
        self.P, self.fp32, self.m = P, fp32, P.m
        self.arena = np.zeros(P.act_elems + 8192, np.float32)
        self.rnd = (lambda a: np.asarray(a, np.float32)) if fp32 else plan.bf16
        self.silu = (lambda z: z * (0.5 * (1 + np.tanh(0.5 * z.astype(np.float64)))).astype(np.float32)) if fp32 else plan.silu_npu
        g, init, shapes, silu, skip = plan_model._graph(model)
        self.init = init

    # -- maps ------------------------------------------------------------------------------------------------------------------
    def _region(self, tensor):
        s = self.P.slots[tensor]; r = self.P.regions[s.region]
        return r["base"], r["pitch"], s.c0, s.level, len(s.li)

    def put(self, tensor, arr):
        """write a logical (H, H, C) map into the tensor's slot (stored channel i <- logical li[i]; pad channels stay 0), data pixels only"""
        base, P, c0, lvl, w = self._region(tensor)
        s = self.P.slots[tensor]; g = plan.geo(lvl, plan.LAY if hasattr(plan, "LAY") else "shr")
        yy, xx = np.meshgrid(np.arange(lvl), np.arange(lvl), indexing="ij"); pix = (g["O"] + yy * g["Wp"] + xx).reshape(-1)
        view = strided(self.arena[base:], shape=(self.P.regions[s.region]["pix"], P), strides=(P * 4, 4))
        flat = np.zeros((lvl * lvl, w), np.float32)
        for i, l in enumerate(s.li):
            if l >= 0: flat[:, i] = arr[:, :, l].reshape(-1)
        view[pix, c0:c0 + w] = self.rnd(flat)

    def get(self, tensor, stored=False):
        """read the tensor's data pixels back: logical (H, H, C) (first stored occurrence of each logical channel) or the stored (H, H, width) map"""
        base, P, c0, lvl, w = self._region(tensor)
        s = self.P.slots[tensor]; g = plan.geo(lvl, "shr")
        yy, xx = np.meshgrid(np.arange(lvl), np.arange(lvl), indexing="ij"); pix = (g["O"] + yy * g["Wp"] + xx).reshape(-1)
        view = strided(self.arena[base:], shape=(self.P.regions[s.region]["pix"], P), strides=(P * 4, 4))
        st = view[pix, c0:c0 + w].reshape(lvl, lvl, w)
        if stored: return st
        out = np.zeros((lvl, lvl, s.C), np.float32)
        for i, l in enumerate(s.li):
            if l >= 0 and not out[:, :, l].any(): out[:, :, l] = st[:, :, i]
        return out

    # -- host passes -----------------------------------------------------------------------------------------------------------
    def planes(self, hp):
        info = hp.info; H = info["level"]; st = self.get(hp.src, stored=True)
        if hp.kind == "planes_avg":
            a = (st[:-1, :-1] + st[1:, :-1] + st[:-1, 1:] + st[1:, 1:]) * np.float32(0.25)
            full = np.zeros_like(st); full[:-1, :-1] = self.rnd(a); st = full        # 79x79 map embedded in the 80 grid: last row / column = the conv's zero pad
        Wp_in = H + 2; w = st.shape[2]
        pad = np.zeros((H + 2, Wp_in, w), np.float32); pad[1:-1, 1:-1] = st
        E = np.zeros((info["pix"], w), np.float32); Op = np.zeros((info["pix"], w), np.float32)
        for k in range(H // 2): E[k * Wp_in:(k + 1) * Wp_in] = pad[2 * k + 1]
        for k in range(1, H // 2 + 1): Op[k * Wp_in:(k + 1) * Wp_in] = pad[2 * k]
        self.arena[info["E"]: info["E"] + E.size] = E.reshape(-1); self.arena[info["O"]: info["O"] + Op.size] = Op.reshape(-1)

    def planes_img(self, hp):
        """layer 0's input: the image (H, H, 3) in row-parity planes, 32-pitch, only the 3 real channels written (the pad channels stay 0)"""
        info = hp.info; H = info["level"]; Wp_in = H + 2; img = self.rnd(self.img)
        E = self.arena[info["E"]: info["E"] + info["pix"] * 32].reshape(info["pix"], 32); O = self.arena[info["O"]: info["O"] + info["pix"] * 32].reshape(info["pix"], 32)
        Ev = E[:(H // 2) * Wp_in].reshape(H // 2, Wp_in, 32); Ov = O[:(H // 2 + 1) * Wp_in].reshape(H // 2 + 1, Wp_in, 32)
        Ev[:, 1:H + 1, :3] = img[0::2]; Ov[1:, 1:H + 1, :3] = img[1::2]

    def host_map(self, hp):
        src = self.get(hp.src)
        if hp.kind == "maxpool":
            p = np.full((src.shape[0] + 4, src.shape[1] + 4, src.shape[2]), -np.inf, np.float32); p[2:-2, 2:-2] = src
            out = np.full_like(src, -np.inf)
            for u in range(5):
                for v in range(5): out = np.maximum(out, p[u:u + src.shape[0], v:v + src.shape[1]])
        else:
            out = np.repeat(np.repeat(src, 2, axis=0), 2, axis=1)
        self.put(hp.dst, out)

    # -- one NPU layer ----------------------------------------------------------------------------------------------------------
    def layer(self, l):
        sp, m = l.spec, self.m
        L = plan.layer_geo(sp, m); M = L["M"]
        rows_per = m
        A = np.zeros((M, sp.K), np.float32)
        for blk in range(M // rows_per):
            parts = []
            for off, sizes, strides in plan.a_walks(sp, m, blk, rows_per):
                v = strided(self.arena[off:], shape=sizes, strides=tuple(x * 4 for x in strides))
                if sp.kind == "p":
                    parts.append(np.array(v[0] if len(sizes) == 4 else v).transpose(1, 0, 2).reshape(rows_per, -1))
                else:
                    parts.append(np.array(v).transpose(2, 0, 1, 3).reshape(rows_per, -1))
            A[blk * rows_per:(blk + 1) * rows_per] = np.concatenate(parts, axis=1) if sp.kind != "p" else parts[0]
        Wm = plan.pack_weights(sp.kind, l.w, l.b, sp.Cin, sp.N, as_float=True)
        Wm = Wm if self.fp32 else plan.bf16(Wm)
        acc = A.astype(np.float64) @ Wm[:sp.K].astype(np.float64) + Wm[sp.K].astype(np.float64)[None, :]
        acc = acc.astype(np.float32)
        out = self.silu(acc) if sp.mode else acc
        out = self.rnd(out)
        r = np.arange(M); c = r % L["Wp"]
        out[~((c >= L["clo"]) & (c <= L["chi"]) & (r < L["hwp"]))] = 0
        Rn = sp.N // 128
        for row in range(M // (4 * m)):
            for col in range(4):
                for off, sizes, strides, is_sink in plan.c_walks(sp, m, row, col, self.P.sink, 32, 4):
                    j0 = 0 if not is_sink else sizes[0] * 0 + (Rn - sizes[0])
                    tiles = np.stack([out[row * 4 * m:(row + 1) * 4 * m, ((j0 + j) * 4 + col) * 32:((j0 + j) * 4 + col) * 32 + 32] for j in range(sizes[0])])
                    dst = strided(self.arena[off:], shape=sizes, strides=tuple(x * 4 for x in strides))
                    dst[...] = tiles

    # -- layer 0: host-computed for now (3x3 stride 2 on the image, Cin 3) ------------------------------------------------------------
    def layer0(self, img_hwc):
        d = self.P.layer0; w, b = d["w"], d["b"]
        x = self.rnd(img_hwc)
        pad = np.zeros((322, 322, 3)); pad[1:-1, 1:-1] = x
        out = np.zeros((160, 160, w.shape[0]))
        wb = (w if self.fp32 else plan.bf16(w)).astype(np.float64)
        for dy in range(3):
            for dx in range(3):
                out += (pad[dy:dy + 320:2, dx:dx + 320:2].reshape(-1, 3) @ wb[:, :, dy, dx].T).reshape(160, 160, -1)
        out = out + (b if self.fp32 else plan.bf16(b)).astype(np.float64)
        out = self.silu(out.astype(np.float32))
        self.put(d["out"], self.rnd(out))

    def run(self, img_hwc, log=None, snap=None, snaps=None):
        """snap: set of layer indices to snapshot (arena copy before and after that layer) into the dict snaps"""
        self.img = img_hwc
        for st in self.P.steps:
            if st[0] == "special": continue
            if st[0] == "host":
                hp = st[1]
                (self.planes_img if hp.kind == "planes_img" else self.planes if hp.kind.startswith("planes") else self.host_map)(hp)
            else:
                l = self.P.layers[st[1]]
                if snap is not None and st[1] in snap: pre = self.arena.copy()
                self.layer(l)
                if snap is not None and st[1] in snap: snaps[st[1]] = (pre, self.arena.copy())
                if log is not None and l.entry == 0: log.append((l.out_tensor, l.node))
