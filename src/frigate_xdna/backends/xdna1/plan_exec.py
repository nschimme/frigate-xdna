"""CPU executor of a plan: runs the whole model in numpy on one flat arena.

Reads and writes through `plan.a_walks` / `plan.b_walk` / `plan.c_walk_col`,
packed weights (stored -> logical maps, duplicated Add rows, R-splits), epilogue
(bias + table SiLU + bf16 + border mask), host passes (parity planes with fused 2x2
AvgPool, max-pool, nearest resize) and layer 0. fp32 mode isolates addressing bugs.
"""


import numpy as np

from . import plan, plan_model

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
        return r["base"], r["pix"], s.c0, s.level, len(s.li)

    def put(self, tensor, arr):
        """Write a logical (H, H, C) map into the tensor's NC32HW slot."""
        base, r_pix, c0, lvl, w = self._region(tensor)
        s = self.P.slots[tensor]
        nc = w // 32
        g = plan.geo(lvl, plan.LAY if hasattr(plan, "LAY") else "shr")
        yy, xx = np.meshgrid(np.arange(lvl), np.arange(lvl), indexing="ij")
        pix = (g["O"] + yy * g["Wp"] + xx).reshape(-1)
        view = self.arena[
            base + (c0 // 32) * r_pix * 32 : base + (c0 // 32 + nc) * r_pix * 32
        ].reshape(nc, r_pix, 32)
        flat = np.zeros((lvl * lvl, w), np.float32)
        for i, ch in enumerate(s.li):
            if ch >= 0:
                flat[:, i] = arr[:, :, ch].reshape(-1)
        view[:, pix, :] = self.rnd(
            flat.reshape(lvl * lvl, nc, 32).transpose(1, 0, 2)
        )

    def get(self, tensor, stored=False):
        """Read the tensor's data pixels back from NC32HW: logical or stored map."""
        base, r_pix, c0, lvl, w = self._region(tensor)
        s = self.P.slots[tensor]
        nc = w // 32
        g = plan.geo(lvl, "shr")
        yy, xx = np.meshgrid(np.arange(lvl), np.arange(lvl), indexing="ij")
        pix = (g["O"] + yy * g["Wp"] + xx).reshape(-1)
        view = self.arena[
            base + (c0 // 32) * r_pix * 32 : base + (c0 // 32 + nc) * r_pix * 32
        ].reshape(nc, r_pix, 32)
        st = view[:, pix, :].transpose(1, 0, 2).reshape(lvl, lvl, w)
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
        nc = w // 32
        pad = np.zeros((H + 2, Wp_in, w), np.float32)
        pad[1 : 1 + src_h, 1 : 1 + src_h] = st
        E = np.zeros((info["pix"], w), np.float32)
        Op = np.zeros((info["pix"], w), np.float32)
        for k in range(H // 2):
            E[k * Wp_in : (k + 1) * Wp_in] = pad[2 * k + 1]
        for k in range(1, H // 2 + 1):
            Op[k * Wp_in : (k + 1) * Wp_in] = pad[2 * k]
        e_nc = E.reshape(info["pix"], nc, 32).transpose(1, 0, 2).reshape(-1)
        o_nc = Op.reshape(info["pix"], nc, 32).transpose(1, 0, 2).reshape(-1)
        self.arena[info["E"] : info["E"] + E.size] = e_nc
        self.arena[info["O"] : info["O"] + Op.size] = o_nc

    def im2col_img(self, hp):
        """Layer 0's input: (H, H, 3) image packed 3x3 stride-2 pad-1 into 32-pitch."""
        info = hp.info
        H = info["src_level"]
        ho = info["level"]
        img = self.rnd(self.img)
        pad = np.zeros((H + 2, H + 2, 3), np.float32)
        pad[1:-1, 1:-1] = img
        cols = np.zeros((ho, ho, 32), np.float32)
        for dy in range(3):
            for dx in range(3):
                k = (dy * 3 + dx) * 3
                cols[:, :, k : k + 3] = pad[dy : dy + H : 2, dx : dx + H : 2]
        view = strided(
            self.arena[info["base"] :],
            shape=(info["pix"], info["pitch"]),
            strides=(info["pitch"] * 4, 4),
        )
        yy, xx = np.meshgrid(np.arange(ho), np.arange(ho), indexing="ij")
        pix = (info["o"] + yy * info["wp"] + xx).reshape(-1)
        view[pix] = cols.reshape(-1, 32)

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

    def _read_a_half(self, sp, mb, half_idx, n_chunks):
        walks = plan.a_walks_half(sp, self.m, mb, half_idx)
        if not walks:
            return []
        arrs = [
            np.array(
                strided(
                    self.arena[off:],
                    shape=sizes,
                    strides=tuple(x * 4 for x in strides),
                )
            )
            for off, sizes, strides in walks
        ]
        if n_chunks > 1 and arrs[0].shape[0] == 1:
            return [
                np.concatenate(arrs[i : i + n_chunks], axis=0)
                for i in range(0, len(arrs), n_chunks)
            ]
        return arrs

    @staticmethod
    def _slice_a_strips(strips, kind, m, rows_per):
        if kind == "t":
            return [
                strip[chunk, :, dx : dx + m].reshape(rows_per, 32)
                for strip in strips
                for chunk in range(strip.shape[0])
                for dx in range(plan.DX_WINDOWS)
            ]
        if kind == "s":
            # walks alternate (parity=0 even, parity=1 odd) for each dy in 0..2
            return [
                strip[chunk, :, dx : dx + m].reshape(rows_per, 32)
                for idx, strip in enumerate(strips)
                for chunk in range(strip.shape[0])
                for dx in ((0, 1) if idx % 2 == 0 else (0,))
            ]
        return [
            strip[chunk, :, :m].reshape(rows_per, 32)
            for strip in strips
            for chunk in range(strip.shape[0])
        ]

    # -- one NPU layer -----------------------------------------------------------------
    def _a_block(self, sp, mb, rows_per):
        """A of one row group as the cores see it: (rows_per, K), tiles in the order
        the core reads them (matching `plan.pack_weights_grouped`)."""
        n_chunks = sp.Cin // 32
        halves0 = self._read_a_half(sp, mb, 0, n_chunks)
        halves1 = self._read_a_half(sp, mb, 1, n_chunks)
        if not halves1:
            halves1 = [np.zeros_like(h0) for h0 in halves0]
        strips = [np.concatenate([h0, h1], axis=1) for h0, h1 in zip(halves0, halves1)]
        return np.concatenate(
            self._slice_a_strips(strips, sp.kind, self.m, rows_per), axis=1
        )

    @staticmethod
    def _unpack_col_weights(sp, wm_flat, lc, g, rn_col):
        n_passes = -(-rn_col // plan.MAX_RN)
        pass_weights = []
        for a_pass in range(n_passes):
            rn_p = min(plan.MAX_RN, rn_col - a_pass * plan.MAX_RN)
            parts = [
                np.array(
                    strided(
                        wm_flat[b_off - sp.w_off :],
                        shape=b_sizes,
                        strides=tuple(x * 4 for x in b_strides),
                    )
                )
                for b_off, b_sizes, b_strides in plan.b_walks_pass(
                    sp, lc, g, rn_col, a_pass, 32, 32
                )
            ]
            bv = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
            b_pass = plan.unpack_pass_weights(sp, bv, rn_p, 32, 32)
            pass_weights.append(
                (
                    rn_p,
                    b_pass[: sp.K].astype(np.float64),
                    b_pass[sp.K].astype(np.float64),
                )
            )
        return pass_weights

    def _write_c_pass(self, cws, rn_p, out):
        if len(cws) == 1:
            c_off, c_sizes, c_strides = cws[0]
            dst = strided(
                self.arena[c_off:],
                shape=c_sizes,
                strides=tuple(x * 4 for x in c_strides),
            )
            if rn_p == 1:
                dst[...] = out
            else:
                dst[...] = np.stack(
                    [out[:, j * 32 : (j + 1) * 32] for j in range(rn_p)]
                )
            return
        for j, (c_off, c_sizes, c_strides) in enumerate(cws):
            dst = strided(
                self.arena[c_off:],
                shape=c_sizes,
                strides=tuple(x * 4 for x in c_strides),
            )
            dst[...] = out[:, j * 32 : (j + 1) * 32]

    def layer(self, layer_obj):
        sp, m = layer_obj.spec, self.m
        L = plan.layer_geo(sp, m)
        rows_per = 4 * m
        wm_flat = plan.pack_weights_grouped(
            sp, layer_obj.w, layer_obj.b, m, as_float=True
        )
        wm_flat = wm_flat if self.fp32 else plan.bf16(wm_flat)
        g, n_groups, sched, _pp = plan.pair_schedule(sp, m, 32, 4)
        for _col, (gr, lc, rn_col, my_m_blks) in enumerate(sched):
            if my_m_blks == 0 or rn_col == 0:
                continue
            pass_weights = self._unpack_col_weights(sp, wm_flat, lc, g, rn_col)
            for mb_idx in range(my_m_blks):
                mb = gr + mb_idx * n_groups
                a_blk = self._a_block(sp, mb, rows_per)
                r0 = mb * rows_per
                r = np.arange(r0, r0 + rows_per)
                c = r % L["Wp"]
                valid = (c >= L["clo"]) & (c <= L["chi"]) & (r < L["hwp"])
                for a_pass, (rn_p, w_pass, bias_pass) in enumerate(pass_weights):
                    acc = (
                        a_blk.astype(np.float64) @ w_pass + bias_pass[None, :]
                    ).astype(np.float32)
                    out = self.silu(acc) if sp.mode else acc
                    out = self.rnd(out)
                    out[~valid] = 0
                    cws = plan.c_walks_pass(sp, m, mb, lc, g, rn_col, a_pass, 32)
                    self._write_c_pass(cws, rn_p, out)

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

    def _run_host_step(self, hp):
        if hp.kind == "im2col_img":
            self.im2col_img(hp)
        elif hp.kind == "planes_img":
            self.planes_img(hp)
        elif hp.kind.startswith("planes"):
            self.planes(hp)
        else:
            self.host_map(hp)

    def _run_layer_step(self, layer_idx, log, snap, snaps):
        layer_obj = self.P.layers[layer_idx]
        take_snap = snap is not None and layer_idx in snap
        pre = self.arena.copy() if take_snap else None
        self.layer(layer_obj)
        if take_snap:
            snaps[layer_idx] = (pre, self.arena.copy())
        if log is not None and layer_obj.entry == 0:
            log.append((layer_obj.out_tensor, layer_obj.node))

    def run(self, img_hwc, log=None, snap=None, snaps=None):
        """Run all plan steps; optionally snapshot arena before/after layers."""
        self.img = img_hwc
        for st in self.P.steps:
            if st[0] == "special":
                continue
            if st[0] == "host":
                self._run_host_step(st[1])
            else:
                self._run_layer_step(st[1], log, snap, snaps)
