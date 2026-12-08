"""CPU executor of a plan: runs the whole model in numpy on one flat arena.

Reads and writes through `plan.a_walks` / `plan.b_walk` / `plan.c_walk_col`,
packed weights (stored -> logical maps, duplicated Add rows, R-splits), epilogue
(bias + table SiLU + bf16 + border mask), host passes (parity planes with fused 2x2
AvgPool, max-pool, nearest resize) and layer 0. fp32 mode isolates addressing bugs.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan  # noqa: E402
import plan_model  # noqa: E402

strided = np.lib.stride_tricks.as_strided


class Exec:
    def __init__(self, P, model, fp32=False):
        self.P, self.fp32, self.m = P, fp32, P.m
        self.arena = np.zeros(P.act_elems + 8192, np.float32)
        self.rnd = (lambda a: np.asarray(a, np.float32)) if fp32 else plan.bf16
        self.silu = (
            (
                lambda z: (
                    z * (0.5 * (1 + np.tanh(0.5 * z.astype(np.float64))))
                ).astype(np.float32)
            )
            if fp32
            else plan.silu_npu
        )
        _, init, _, _, _ = plan_model._graph(model)
        self.init = init

    # -- maps --------------------------------------------------------------------------
    def _region(self, tensor):
        s = self.P.slots[tensor]
        r = self.P.regions[s.region]
        return r["base"], r["pitch"], s.c0, s.level, len(s.li)

    def put(self, tensor, arr):
        """Write a logical (H, H, C) map into the tensor's slot, data pixels only."""
        base, P, c0, lvl, w = self._region(tensor)
        s = self.P.slots[tensor]
        g = plan.geo(lvl, plan.LAY if hasattr(plan, "LAY") else "shr")
        yy, xx = np.meshgrid(np.arange(lvl), np.arange(lvl), indexing="ij")
        pix = (g["O"] + yy * g["Wp"] + xx).reshape(-1)
        view = strided(
            self.arena[base:],
            shape=(self.P.regions[s.region]["pix"], P),
            strides=(P * 4, 4),
        )
        flat = np.zeros((lvl * lvl, w), np.float32)
        for i, ch in enumerate(s.li):
            if ch >= 0:
                flat[:, i] = arr[:, :, ch].reshape(-1)
        view[pix, c0 : c0 + w] = self.rnd(flat)

    def get(self, tensor, stored=False):
        """Read the tensor's data pixels back: logical (H, H, C) or stored map."""
        base, P, c0, lvl, w = self._region(tensor)
        s = self.P.slots[tensor]
        g = plan.geo(lvl, "shr")
        yy, xx = np.meshgrid(np.arange(lvl), np.arange(lvl), indexing="ij")
        pix = (g["O"] + yy * g["Wp"] + xx).reshape(-1)
        view = strided(
            self.arena[base:],
            shape=(self.P.regions[s.region]["pix"], P),
            strides=(P * 4, 4),
        )
        st = view[pix, c0 : c0 + w].reshape(lvl, lvl, w)
        if stored:
            return st
        out = np.zeros((lvl, lvl, s.C), np.float32)
        for i, ch in enumerate(s.li):
            if ch >= 0 and not out[:, :, ch].any():
                out[:, :, ch] = st[:, :, i]
        return out

    # -- host passes -------------------------------------------------------------------
    def planes(self, hp):
        info = hp.info
        H = info["level"]  # even plane size (may be src_level + 1 if src is odd)
        st = self.get(hp.src, stored=True)
        src_h = st.shape[0]
        if hp.kind == "planes_avg":
            a = (
                st[:-1, :-1] + st[1:, :-1] + st[:-1, 1:] + st[1:, 1:]
            ) * np.float32(0.25)
            full = np.zeros_like(st)
            full[:-1, :-1] = self.rnd(a)
            st = full
        Wp_in = H + 2
        w = st.shape[2]
        pad = np.zeros((H + 2, Wp_in, w), np.float32)
        pad[1 : 1 + src_h, 1 : 1 + src_h] = st
        E = np.zeros((info["pix"], w), np.float32)
        Op = np.zeros((info["pix"], w), np.float32)
        for k in range(H // 2):
            E[k * Wp_in : (k + 1) * Wp_in] = pad[2 * k + 1]
        for k in range(1, H // 2 + 1):
            Op[k * Wp_in : (k + 1) * Wp_in] = pad[2 * k]
        self.arena[info["E"] : info["E"] + E.size] = E.reshape(-1)
        self.arena[info["O"] : info["O"] + Op.size] = Op.reshape(-1)

    def planes_img(self, hp):
        """Layer 0's input: (H, H, 3) image in row-parity planes, 32-pitch."""
        info = hp.info
        H = info["level"]
        Wp_in = H + 2
        img = self.rnd(self.img)
        E = self.arena[info["E"] : info["E"] + info["pix"] * 32].reshape(
            info["pix"], 32
        )
        Op = self.arena[info["O"] : info["O"] + info["pix"] * 32].reshape(
            info["pix"], 32
        )
        Ev = E[: (H // 2) * Wp_in].reshape(H // 2, Wp_in, 32)
        Ov = Op[: (H // 2 + 1) * Wp_in].reshape(H // 2 + 1, Wp_in, 32)
        Ev[:, 1 : H + 1, :3] = img[0::2]
        Ov[1:, 1 : H + 1, :3] = img[1::2]

    def host_map(self, hp):
        src = self.get(hp.src)
        if hp.kind == "copy":
            out = src
        elif hp.kind == "avgpool":
            a = (
                src[:-1, :-1] + src[1:, :-1] + src[:-1, 1:] + src[1:, 1:]
            ) * np.float32(0.25)
            out = self.rnd(a)
        elif hp.kind == "maxpool":
            k = int(hp.info.get("k", 5))
            st = int(hp.info.get("stride", 1))
            pd = int(hp.info.get("pad", 2))
            hs, ws, ch = src.shape
            ho = (hs + 2 * pd - k) // st + 1
            wo = (ws + 2 * pd - k) // st + 1
            p = np.full((hs + 2 * pd, ws + 2 * pd, ch), -np.inf, np.float32)
            p[pd : pd + hs, pd : pd + ws] = src
            out = np.full((ho, wo, ch), -np.inf, np.float32)
            for u in range(k):
                for v in range(k):
                    out = np.maximum(
                        out, p[u : u + st * ho : st, v : v + st * wo : st]
                    )
        else:
            sc = int(hp.info.get("scale", 2))
            out = np.repeat(np.repeat(src, sc, axis=0), sc, axis=1)
        self.put(hp.dst, out)

    # -- one NPU layer -----------------------------------------------------------------
    def layer(self, layer_obj):
        sp, m = layer_obj.spec, self.m
        L = plan.layer_geo(sp, m)
        rows_per = 4 * m
        Wm = plan.pack_weights(
            sp.kind, layer_obj.w, layer_obj.b, sp.Cin, sp.N, as_float=True
        )
        Wm = Wm if self.fp32 else plan.bf16(Wm)
        Wm_flat = Wm.reshape(-1)
        g, n_groups, sched = plan.col_schedule(sp, m, 32, 4)
        for col, (gr, lc, rn_col, my_m_blks) in enumerate(sched):
            if my_m_blks == 0:
                continue
            b_off, b_sizes, b_strides = plan.b_walk(sp, lc, g, rn_col, 32, 32)
            bv = strided(
                Wm_flat[b_off - sp.w_off :],
                shape=b_sizes,
                strides=tuple(x * 4 for x in b_strides),
            )
            bv = np.array(bv)
            if bv.ndim == 3:
                bv = bv[None]  # (rn_col, k_tiles, 32, 32)
            # Reassemble per-column B tiles into (sp.K + 32, rn_col * 32)
            B_col = (
                bv.transpose(1, 2, 0, 3)
                .reshape(sp.K + 32, rn_col * 32)
            )
            W_col = B_col[: sp.K].astype(np.float64)
            bias_col = B_col[sp.K].astype(np.float64)
            for mb_idx in range(my_m_blks):
                mb = gr + mb_idx * n_groups
                parts = []
                for off, sizes, strides in plan.a_walks(sp, m, mb, rows_per, rn_col):
                    v = strided(
                        self.arena[off:],
                        shape=sizes,
                        strides=tuple(x * 4 for x in strides),
                    )
                    if sp.kind == "p":
                        src_v = v[0] if len(sizes) == 4 else v
                        parts.append(
                            np.array(src_v).transpose(1, 0, 2).reshape(rows_per, -1)
                        )
                    else:
                        parts.append(
                            np.array(v).transpose(2, 0, 1, 3).reshape(rows_per, -1)
                        )
                A_blk = (
                    np.concatenate(parts, axis=1) if sp.kind != "p" else parts[0]
                )
                acc = (
                    A_blk.astype(np.float64) @ W_col + bias_col[None, :]
                ).astype(np.float32)
                out = self.silu(acc) if sp.mode else acc
                out = self.rnd(out)
                r0 = mb * rows_per
                r = np.arange(r0, r0 + rows_per)
                c = r % L["Wp"]
                out[~((c >= L["clo"]) & (c <= L["chi"]) & (r < L["hwp"]))] = 0
                c_off, c_sizes, c_strides = plan.c_walk_col(
                    sp, m, mb, lc, g, rn_col, 32
                )
                dst = strided(
                    self.arena[c_off:],
                    shape=c_sizes,
                    strides=tuple(x * 4 for x in c_strides),
                )
                if rn_col == 1:
                    dst[...] = out
                else:
                    dst[...] = np.stack(
                        [
                            out[:, j * 32 : (j + 1) * 32]
                            for j in range(rn_col)
                        ]
                    )

    def layer0(self, img_hwc):
        d = self.P.layer0
        w, b = d["w"], d["b"]
        h = img_hwc.shape[0]
        ho = h // 2
        x = self.rnd(img_hwc)
        pad = np.zeros((h + 2, h + 2, 3))
        pad[1:-1, 1:-1] = x
        out = np.zeros((ho, ho, w.shape[0]))
        wb = (w if self.fp32 else plan.bf16(w)).astype(np.float64)
        for dy in range(3):
            for dx in range(3):
                patch = pad[dy : dy + h : 2, dx : dx + h : 2].reshape(-1, 3)
                out += (patch @ wb[:, :, dy, dx].T).reshape(ho, ho, -1)
        out = out + (b if self.fp32 else plan.bf16(b)).astype(np.float64)
        out = self.silu(out.astype(np.float32))
        self.put(d["out"], self.rnd(out))

    def run(self, img_hwc, log=None, snap=None, snaps=None):
        """Run all plan steps; optionally snapshot arena before/after layers."""
        self.img = img_hwc
        for st in self.P.steps:
            if st[0] == "special":
                continue
            if st[0] == "host":
                hp = st[1]
                if hp.kind == "planes_img":
                    self.planes_img(hp)
                elif hp.kind.startswith("planes"):
                    self.planes(hp)
                else:
                    self.host_map(hp)
            else:
                layer_obj = self.P.layers[st[1]]
                if snap is not None and st[1] in snap:
                    pre = self.arena.copy()
                self.layer(layer_obj)
                if snap is not None and st[1] in snap:
                    snaps[st[1]] = (pre, self.arena.copy())
                if log is not None and layer_obj.entry == 0:
                    log.append((layer_obj.out_tensor, layer_obj.node))
