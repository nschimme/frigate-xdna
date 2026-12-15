"""Check compiled XDNA1 segments for runtime sequences that hang. No device.

usage: check_stream.py WORKDIR MODEL.onnx
    (WORKDIR holds seg<a>_<b>/design.prj for every segment of MODEL's plan, as
    compile_model writes them)

Each segment's runtime sequence runs against a model of the array built from
its `aie.mlir`: the shim task queues (`queue_depth` unfinished tasks per channel,
from the device profile), the memtile and core object FIFOs with their compiled
depths, the A split, the B broadcast and the C join, and one program per core
that mirrors `core_fn` in `kernels/unified_gen.py` (the header tile, then per
layer, M-block, pass, group and chunk: one A strip, `n_dx` B tiles per output
tile, then bias tiles and C out). The host program runs in order. A start that
finds its channel full or an await runs the array until nothing moves; if it
still cannot go on, the sequence hangs there. Because `dma_free_task` does not
wait, a freed non-token task must have completion causally proven through an
awaited token before its channel's descriptors may be reused.

Given the model, every B tile a core takes is checked against what it expects
at that point: the header tile of its column for the next batch, or the next
weight tile of the layer and pass it is computing. A segment passes when the
host program ends with every task finished and awaited (where it asks for a
token), every FIFO empty and every core back to waiting for a header after the
last batch of the segment.
"""

import itertools
import math
import os
import re
import sys
from collections import deque

K, N = 32, 32  # the k and n tile widths unified_gen asserts
ARG_A, ARG_W, ARG_ACT = 0, 1, 2  # runtime sequence arguments (A, W, ACT)
SEG_DIR = re.compile(r"^seg(\d+)_(\d+)$")
DESIGN_PRJ = "design.prj"
SEQ_MLIR = "input_with_addresses.mlir"
AIE_MLIR = "aie.mlir"

EVENT = re.compile(
    r"(?P<val>%\w+) = aiex\.dma_configure_task_for @(?P<fifo>\w+?)(?:__shim_alloc)?"
    r" \{(?P<bd>.*?)aie\.end\s*\}(?P<attr> \{[^}]*\})?"
    r"|aiex\.dma_start_task\((?P<start>%\w+)\)"
    r"|aiex\.dma_await_task\((?P<wait>%\w+)\)"
    r"|aiex\.dma_free_task\((?P<free>%\w+)\)",
    re.S,
)
BD = re.compile(
    r"aie\.dma_bd\(%arg(?P<arg>\d+) : memref<[^>]*> offset = (?P<off>\d+)"
    r" len = (?P<len>\d+)(?: sizes = \[(?P<sizes>[\d, ]*)\]"
    r" strides = \[(?P<strides>[\d, ]*)\])?"
)
FIFO = re.compile(
    r"^\s*aie\.objectfifo @(?P<name>\w+)\((?P<args>.*)\) : "
    r"!aie\.objectfifo<memref<(?P<shape>[^>]*)>>",
    re.M,
)
LINK = re.compile(
    r"aie\.objectfifo\.link \[(?P<src>[^\]]*)\] -> \[(?P<dst>[^\]]*)\]"
)
CORE = re.compile(r"aie\.core\((%\w+)\)")
ACQUIRE = re.compile(r"aie\.objectfifo\.acquire @(\w+)\((Consume|Produce), \d+\)")
CORE_ID = re.compile(r"^C_L1L2_(\d+)_(\d+)$")


class StreamError(Exception):
    """The sequence cannot be followed any further."""


def _backend():
    try:
        from frigate_xdna.backends.xdna1 import plan
    except ImportError:
        src = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "src")
        )
        sys.path.insert(0, src)
        from frigate_xdna.backends.xdna1 import plan
    from frigate_xdna import npu_profiles

    return plan, npu_profiles


# ---------------------------------------------------------------------------------
# The compiled topology (aie.mlir)
# ---------------------------------------------------------------------------------


def _parse_fifos(text):
    fifos = {}  # name: (depth, elements, consumer count)
    for f in FIFO.finditer(text):
        args = f["args"]
        tail = args[args.rfind("}") + 1 :]
        depths = [int(d) for d in re.findall(r"\b(\d+) : i32", tail)]
        if not depths or min(depths) <= 0:
            raise StreamError(f"FIFO {f['name']} has invalid depth {depths}")
        cons = re.search(r"\{([^}]*)\}", args)
        n_cons = len(re.findall(r"%\w+", cons[1])) if cons else 1
        dims = [int(d) for d in f["shape"].split("x")[:-1]]
        # where producer and consumer depths differ, the smaller one
        fifos[f["name"]] = (min(depths), math.prod(dims), n_cons)
    return fifos


def _parse_cores(text):
    cores = {}  # (col, row): {"A": name, "B": name, "C": name}
    starts = [c.start() for c in CORE.finditer(text)] + [len(text)]
    for lo, hi in zip(starts, starts[1:]):
        used = {}
        for name, _port in ACQUIRE.findall(text[lo:hi]):
            used.setdefault(name[0], set()).add(name)
        if sorted(used) != ["A", "B", "C"] or any(len(v) != 1 for v in used.values()):
            raise StreamError(f"a core uses FIFOs {used}, not one each of A, B, C")
        fifos = {ch: next(iter(v)) for ch, v in used.items()}
        m = CORE_ID.match(fifos["C"])
        if not m:
            raise StreamError(
                f"core output FIFO {fifos['C']} is not C_L1L2_<col>_<row>"
            )
        key = (int(m[1]), int(m[2]))
        if key in cores:
            raise StreamError(f"aie.mlir defines duplicate core {key}")
        cores[key] = fifos
    if not cores:
        raise StreamError("aie.mlir defines no cores")
    cols = sorted({key[0] for key in cores})
    if cols != list(range(len(cols))):
        raise StreamError(f"core columns {cols} are not contiguous from 0")
    return cores, len(cols)


class Topology:
    """FIFO depths and object sizes, links and per-core FIFOs from `aie.mlir`."""

    def __init__(self, text):
        text = re.sub(r"//[^\n]*", "", text)
        dev = re.search(r"aie\.device\((\w+)\)", text)
        if not dev:
            raise StreamError("aie.mlir names no device")
        self.device = dev[1]
        self.fifos = _parse_fifos(text)
        self.links = [
            (re.findall(r"@(\w+)", lk["src"]), re.findall(r"@(\w+)", lk["dst"]))
            for lk in LINK.finditer(text)
        ]
        if not self.links:
            raise StreamError("aie.mlir defines no objectfifo links")
        self.cores, self.n_cols = _parse_cores(text)

    def depth(self, name):
        if name not in self.fifos:
            raise StreamError(f"aie.mlir declares no FIFO {name}")
        return self.fifos[name][0]

    def elems(self, name):
        if name not in self.fifos:
            raise StreamError(f"aie.mlir declares no FIFO {name}")
        return self.fifos[name][1]


def profile_key(device):
    if device.startswith("npu2"):
        return "npu2"
    if device.startswith("npu1") or device == "npu":
        return "npu"
    raise StreamError(f"no device profile for aie.device({device})")


# ---------------------------------------------------------------------------------
# The array
# ---------------------------------------------------------------------------------


class Core:
    __slots__ = (
        "col",
        "row",
        "a",
        "a_cap",
        "a_done",
        "b",
        "b_cap",
        "b_done",
        "c_n",
        "c_cap",
        "c_deps",
        "pending_deps",
        "gen",
        "at_header",
        "batches",
        "wait",
        "ops",
        "bad_tile",
    )

    def __init__(self, col, row, a_cap, b_cap, c_cap):
        self.col, self.row = col, row
        self.a, self.b = deque(), deque()  # L1 objects (B: W offset of each tile)
        self.a_done, self.b_done = deque(), deque()  # last object's source Task
        self.a_cap, self.b_cap, self.c_cap = a_cap, b_cap, c_cap
        self.c_n = 0  # filled C objects not yet taken by the memtile
        self.c_deps = deque()
        self.pending_deps = set()
        self.at_header = False
        self.batches = 0  # header tiles taken
        self.wait = None
        self.ops = 0
        self.bad_tile = False

    def take_a(self):
        self.a.popleft()
        dt = self.a_done.popleft()
        if dt is not None:
            self.pending_deps.add(dt)

    def take_b(self):
        tag = self.b.popleft()
        dt = self.b_done.popleft()
        if dt is not None:
            self.pending_deps.add(dt)
        return tag

    def push_c(self):
        self.c_n += 1
        self.c_deps.append(frozenset(self.pending_deps))
        self.pending_deps.clear()

    @property
    def name(self):
        return f"core col {self.col} row {self.row}"


class Split:
    """Memtile FIFO fed by a shim, forwarding each object (or its parts) to the
    consumer FIFOs of its link; a part moves when every consumer has room."""

    def __init__(self, name, cap, parts):
        self.name, self.cap = name, cap
        self.buf = deque()
        self.done_buf = deque()
        self.parts = parts  # [cursor, [cores], "a" | "b"]

    def _forward_part(self, part):
        cores, attr = part[1], part[2]
        cap = cores[0].a_cap if attr == "a" else cores[0].b_cap
        qs = [getattr(c, attr) for c in cores]
        dqs = [c.a_done if attr == "a" else c.b_done for c in cores]
        moved = False
        while part[0] < len(self.buf) and all(len(q) < cap for q in qs):
            idx = part[0]
            obj = self.buf[idx]
            dt = self.done_buf[idx]
            for q, dq in zip(qs, dqs):
                q.append(obj)
                dq.append(dt)
            part[0] += 1
            moved = True
        return moved

    def step(self):
        moved = False
        for part in self.parts:
            moved |= self._forward_part(part)
        while self.buf and all(p[0] > 0 for p in self.parts):
            self.buf.popleft()
            self.done_buf.popleft()
            for p in self.parts:
                p[0] -= 1
        return moved

    def empty(self):
        return not self.buf


class Join:
    """Memtile FIFO assembled from the C objects of several cores."""

    def __init__(self, name, cap, cores):
        self.name, self.cap, self.cores = name, cap, cores
        self.moved = [0] * len(cores)
        self.slot_deps = []
        self.drained = 0

    def _record_slot(self, slot, deps):
        while len(self.slot_deps) <= slot:
            self.slot_deps.append(set())
        self.slot_deps[slot].update(deps)

    def step(self):
        moved = False
        for i, c in enumerate(self.cores):
            while c.c_n and self.moved[i] - self.drained < self.cap:
                c.c_n -= 1
                self._record_slot(self.moved[i], c.c_deps.popleft())
                self.moved[i] += 1
                moved = True
        return moved

    def ready(self):
        return min(self.moved) - self.drained

    def empty(self):
        return max(self.moved) == self.drained


class Task:
    __slots__ = (
        "var",
        "fifo",
        "n",
        "tags",
        "pos",
        "token",
        "started",
        "done",
        "awaited",
        "freed",
        "proven",
        "deps",
        "arg",
    )

    def __init__(self, var, fifo, n, tags, token, arg):
        self.var, self.fifo, self.n, self.tags = var, fifo, n, tags
        self.token, self.arg = token, arg
        self.pos = 0
        self.started = self.done = self.awaited = self.freed = self.proven = False
        self.deps = set()


def _step_fill(end, t):
    moved = False
    while t.pos < t.n and len(end.buf) < end.cap:
        end.buf.append(t.tags[t.pos] if t.tags else None)
        t.pos += 1
        end.done_buf.append(t if t.pos == t.n else None)
        moved = True
    return moved


def _step_drain(end, t):
    take = min(end.ready(), t.n - t.pos)
    if take:
        for _ in range(take):
            if end.drained < len(end.slot_deps):
                t.deps.update(end.slot_deps[end.drained])
                end.slot_deps[end.drained] = ()
            end.drained += 1
        t.pos += take
        return True
    return False


class Channel:
    def __init__(self, name, end):
        self.name, self.end = name, end  # end: Split (fill) or Join (drain)
        self.queue = deque()
        self.unproven_started = deque()
        self.unproven_freed = []

    def mark_proven(self, task):
        if task.proven:
            return
        while self.unproven_started:
            head = self.unproven_started.popleft()
            head.proven = True
            if head is task:
                break
        task.proven = True

    def check_no_unproven_free(self, new_var):
        self.unproven_freed = [u for u in self.unproven_freed if not u.proven]
        if self.unproven_freed:
            u = self.unproven_freed[0]
            raise StreamError(
                f"{new_var} on {self.name} reuses descriptors after free of "
                f"{u.var} before completion is proven"
            )

    def step(self):
        moved = False
        end, q = self.end, self.queue
        step_fn = _step_fill if isinstance(end, Split) else _step_drain
        while q:
            t = q[0]
            moved |= step_fn(end, t)
            if t.pos < t.n:
                break
            t.done = True
            q.popleft()
        return moved


def _object_offsets(off, length, sizes, strides, rep, obj):
    """W offset of each `obj`-element object a shim task sends, in order."""
    dims = list(sizes) if sizes else [length]
    strd = list(strides) if strides else [1]
    if not dims or any(d <= 0 for d in dims):
        raise StreamError(f"BD has non-positive dims {dims}")
    total = length * (rep + 1)
    if rep and math.prod(dims) == length:
        dims, strd = [rep + 1] + dims, [0] + strd
    if math.prod(dims) != total or len(dims) != len(strd):
        raise StreamError(f"cannot follow BD sizes {sizes} len {length} repeat {rep}")
    # the dense suffix of the walk: objects are consecutive runs inside it
    i, dense = len(dims) - 1, dims[-1]
    if strd[-1] != 1:
        raise StreamError(f"B walk with inner stride {strd[-1]}")
    while i > 0 and strd[i - 1] == dense:
        i -= 1
        dense *= dims[i]
    if dense % obj:
        raise StreamError(
            f"B walk {sizes} / {strides} does not carry whole {obj}-element tiles"
        )
    per = dense // obj
    out = []
    for idx in itertools.product(*(range(d) for d in dims[:i])):
        base = off + sum(a * s for a, s in zip(idx, strd))
        out.extend(base + j * obj for j in range(per))
    return out


class Simulation:
    def __init__(self, topo, plan_obj, seg, queue_depth):
        plan, _ = _backend()
        self.plan, self.plan_obj, self.seg = plan, plan_obj, seg
        self.queue_depth = queue_depth
        self.errors = []
        self.m = plan_obj.m
        n_cols = self.n_cols = topo.n_cols
        specs = [layer.spec for layer in plan_obj.layers]
        self.specs = specs
        _, offs = plan.pack_seg_headers(
            specs,
            plan_obj.segments,
            plan_obj.m,
            k=K,
            n=N,
            n_cols=n_cols,
            base_w_elems=plan_obj.w_weights_elems,
        )
        # W offset -> (seg, batch, col)
        self.headers = {o: key for key, o in offs.items()}
        self.n_batches = -(-(seg[1] - seg[0]) // plan.HDR_SLOTS)
        self._layer = {}

        self.cores = {
            (col, row): Core(
                col, row, topo.depth(f["A"]), topo.depth(f["B"]), topo.depth(f["C"])
            )
            for (col, row), f in sorted(topo.cores.items())
        }
        self._wire_links(topo)
        self.fill_order = [
            c for c in self.channels.values() if isinstance(c.end, Split)
        ]
        self.drain_order = [
            c for c in self.channels.values() if isinstance(c.end, Join)
        ]
        self.core_list = list(self.cores.values())
        self.fatal = None
        for c in self.core_list:
            c.gen = self._program(c)

    def _wire_links(self, topo):
        users = {}
        for key in self.cores:
            for ch in ("A", "B"):
                users.setdefault(topo.cores[key][ch], []).append(self.cores[key])
        by_c_name = {topo.cores[k]["C"]: c for k, c in self.cores.items()}
        self.splits, self.joins, self.channels, self.obj = [], [], {}, {}
        linked = set()
        for src, dst in topo.links:
            if all(d in users for d in dst) and len(src) == 1:
                linked.update(dst)
                self._add_split(topo, src[0], dst, users)
            elif len(dst) == 1 and all(s in by_c_name for s in src):
                linked.update(src)
                jn = Join(dst[0], topo.depth(dst[0]), [by_c_name[s] for s in src])
                self.joins.append(jn)
                self.channels[dst[0]] = Channel(dst[0], jn)
                self.obj[dst[0]] = topo.elems(dst[0])
            else:
                raise StreamError(f"cannot model link {src} -> {dst}")
        self._check_core_fifos(topo, linked)

    def _add_split(self, topo, src_name, dst, users):
        parts = [[0, users[d], d[0].lower()] for d in dst]
        for d in dst:
            want = topo.fifos[d][2]
            if len(users[d]) != want:
                raise StreamError(f"{d}: {len(users[d])} cores use it, {want} declared")
        sp = Split(src_name, topo.depth(src_name), parts)
        self.splits.append(sp)
        self.channels[src_name] = Channel(src_name, sp)
        self.obj[src_name] = topo.elems(src_name)

    def _check_core_fifos(self, topo, linked):
        want = {
            "A": self.plan.strip_pixels(self.plan_obj.m) * K,
            "B": K * N,
            "C": self.plan_obj.m * N,
        }
        for f in topo.cores.values():
            for ch, n in want.items():
                if f[ch] not in linked:
                    raise StreamError(f"core FIFO {f[ch]} is not linked")
                if topo.elems(f[ch]) != n:
                    raise StreamError(
                        f"{f[ch]} holds {topo.elems(f[ch])} elements, cores use {n}"
                    )

    # --- core program -----------------------------------------------------------

    def _layer_info(self, li, col):
        key = (li, col)
        if key not in self._layer:
            plan = self.plan
            sp = self.specs[li]
            g, ng, sched, pp = plan.pair_schedule(sp, self.m, N, self.n_cols)
            gr, lc, rn_col, mbs = sched[col]
            hwp = plan.layer_geo(sp, self.m)["hwp"]
            passes = pp[col // 2] if self.n_cols == 4 else pp[col]
            dx = {"p": [1], "t": [3, 3, 3], "s": [2, 1, 2, 1, 2, 1]}[sp.kind]
            starts = [
                plan.b_walks_pass(sp, lc, g, rn_col, ap, K, N)[0][0]
                if rn_col > ap * plan.MAX_RN
                else None
                for ap in range(passes)
            ]
            self._layer[key] = (
                gr, ng, hwp, mbs, passes, rn_col, dx, sp.Cin // K, starts
            )
        return self._layer[key]

    def _bad_tile(self, core, what, got):
        if not core.bad_tile:
            core.bad_tile = True
            seen = self.headers.get(got)
            got_s = f"the header tile of {seen}" if seen else f"W offset {got}"
            self.errors.append(f"{core.name}: expects {what}, gets {got_s}")

    def _consume_header(self, core):
        core.at_header = True
        while not core.b:
            core.wait = ("a header tile", None)
            yield
        core.at_header = False
        tag = core.b[0]
        hdr = self.headers.get(tag)
        want = (self.seg, core.batches, core.col)
        if hdr is None:
            self.fatal = (
                f"{core.name}: expects the header tile of {want}, gets W offset {tag}"
            )
            return None
        if hdr != want:
            self.errors.append(
                f"{core.name}: expects the header tile of {want}, gets {hdr}"
            )
        core.take_b()
        core.batches += 1
        core.ops += 1
        return hdr

    def _run_chunk_b(self, core, li, mb, ap, rn_p, n_dx, nxt):
        kn = K * N
        for _q in range(rn_p):
            while len(core.b) < n_dx:
                core.wait = ("B", li, mb, ap)
                yield
            for _ in range(n_dx):
                tag = core.take_b()
                if tag != nxt:
                    self._bad_tile(core, f"layer {li} pass {ap} W offset {nxt}", tag)
                nxt += kn
            core.ops += 1
        return nxt

    def _run_bias_c(self, core, li, mb, ap, rn_p, nxt):
        kn = K * N
        for _q in range(rn_p):
            while not core.b:
                core.wait = ("bias B", li, mb, ap)
                yield
            while core.c_n >= core.c_cap:
                core.wait = ("room for C", li, mb, ap)
                yield
            tag = core.take_b()
            if tag != nxt:
                self._bad_tile(
                    core, f"layer {li} pass {ap} bias at W offset {nxt}", tag
                )
            nxt += kn
            core.push_c()
            core.ops += 1

    def _run_pass(self, core, li, mb, ap, rn_p, dx, n_chunks, nxt, skip_a=False):
        for n_dx in dx:
            for _c in range(n_chunks):
                if not skip_a:
                    while not core.a:
                        core.wait = ("A", li, mb, ap)
                        yield
                nxt = yield from self._run_chunk_b(core, li, mb, ap, rn_p, n_dx, nxt)
                if not skip_a:
                    core.take_a()
                core.ops += 1
        yield from self._run_bias_c(core, li, mb, ap, rn_p, nxt)

    def _program(self, core):
        max_rn = self.plan.MAX_RN
        is_2x2 = f"A_L2L1_p{core.col // 2}_r{core.row}" in self.channels or (
            self.n_cols == 4
        )
        while True:
            hdr = yield from self._consume_header(core)
            if hdr is None:
                return
            (h0, h1), b_idx, h_col = hdr
            b0 = h0 + b_idx * self.plan.HDR_SLOTS
            for li in range(b0, min(h1, b0 + self.plan.HDR_SLOTS)):
                info = self._layer_info(li, h_col)
                gr, ng, hwp, mbs, passes, rn_col, dx, n_chunks, starts = info
                for mb in range(mbs):
                    skip_a = (
                        is_2x2
                        and core.row >= 2
                        and (gr + mb * ng) * 4 * self.m + 2 * self.m >= hwp
                    )
                    for ap in range(passes):
                        rn_p = max(0, min(max_rn, rn_col - ap * max_rn))
                        yield from self._run_pass(
                            core, li, mb, ap, rn_p, dx, n_chunks, starts[ap], skip_a
                        )

    # --- running ------------------------------------------------------------------

    def run(self):
        """Run the array until nothing moves."""
        moving = True
        while moving and self.fatal is None:
            moving = False
            for ch in self.fill_order:
                moving |= ch.step()
            for sp in self.splits:
                moving |= sp.step()
            for c in self.core_list:
                before = c.ops
                next(c.gen, None)
                moving |= c.ops != before
            for jn in self.joins:
                moving |= jn.step()
            for ch in self.drain_order:
                moving |= ch.step()
        if self.fatal is not None:
            raise StreamError(self.fatal)

    def prove(self, task):
        self.channels[task.fifo].mark_proven(task)
        for dep in task.deps:
            self.channels[dep.fifo].mark_proven(dep)

    def run_until_done(self, task):
        if not task.done:
            self.run()
        return task.done

    def run_until_room(self, ch):
        if len(ch.queue) >= self.queue_depth:
            self.run()
        return len(ch.queue) < self.queue_depth

    def stuck(self):
        out = []
        for c in self.core_list:
            if not c.at_header:
                what, *where = c.wait
                at = (
                    f" (layer {where[0]} M-block {where[1]} pass {where[2]})"
                    if where[0] is not None
                    else ""
                )
                out.append(f"{c.name} waits for {what}{at}")
        for ch in self.channels.values():
            if ch.queue:
                t = ch.queue[0]
                out.append(f"{t.var} on {ch.name} stops at {t.pos}/{t.n} objects")
        more = f" (+{len(out) - 6} more)" if len(out) > 6 else ""
        return "; ".join(out[:6]) + more

    def task(self, e):
        fifo = e["fifo"]
        if fifo not in self.channels:
            raise StreamError(f"{e['val']}: no shim channel {fifo}")
        obj = self.obj[fifo]
        rep = re.search(r"repeat_count = (\d+)", e["attr"] or "")
        rep = int(rep[1]) if rep else 0
        token = "issue_token = true" in (e["attr"] or "")
        bds = list(BD.finditer(e["bd"]))
        if len(bds) != 1:
            raise StreamError(f"{e['val']}: {len(bds)} buffer descriptors, expected 1")
        bd = bds[0]
        length, arg = int(bd["len"]), int(bd["arg"])
        total = length * (rep + 1)
        if total <= 0:
            raise StreamError(f"{e['val']} on {fifo}: non-positive transfer {total}")
        if total % obj:
            raise StreamError(
                f"{e['val']} on {fifo}: {total} elements is not a whole number of"
                f" {obj}-element objects"
            )
        tags = None
        if fifo.startswith("B"):
            sizes = (
                [int(v) for v in bd["sizes"].split(",")] if bd["sizes"] else None
            )
            strides = (
                [int(v) for v in bd["strides"].split(",")] if bd["strides"] else None
            )
            tags = _object_offsets(int(bd["off"]), length, sizes, strides, rep, obj)
        return Task(e["val"], fifo, total // obj, tags, token, arg)


def _check_arg(t, errors):
    want = {"A": (ARG_A, ARG_ACT), "B": (ARG_W,), "C": (ARG_ACT,)}[t.fifo[0]]
    if t.arg not in want:
        errors.append(f"{t.var} on {t.fifo} reads %arg{t.arg}")


def _handle_start(sim, tasks, tvar):
    t = tasks.get(tvar)
    if t is None or t.started:
        raise StreamError(f"start of {tvar}: not configured or started twice")
    ch = sim.channels[t.fifo]
    if not sim.run_until_room(ch):
        raise StreamError(
            f"start of {t.var} on {t.fifo} never returns: "
            f"{sim.queue_depth} tasks queued, none finishes. {sim.stuck()}"
        )
    t.started = True
    ch.queue.append(t)
    ch.unproven_started.append(t)


def _handle_wait(sim, tasks, tvar):
    t = tasks.get(tvar)
    if t is None or not t.started or t.awaited or t.freed:
        raise StreamError(f"await of {tvar}: not started, awaited twice, or freed")
    if not t.token:
        raise StreamError(f"await of {t.var} on {t.fifo}, which issues no token")
    if not sim.run_until_done(t):
        raise StreamError(
            f"await of {t.var} on {t.fifo} never returns. {sim.stuck()}"
        )
    t.awaited = True
    sim.prove(t)


def _handle_free(sim, tasks, tvar):
    t = tasks.get(tvar)
    if t is None or not t.started or t.freed:
        raise StreamError(f"free of {tvar}: not started or freed twice")
    if t.token and not t.awaited:
        raise StreamError(
            f"free of {t.var} on {t.fifo} before awaiting its token"
        )
    t.freed = True
    if not t.proven:
        sim.channels[t.fifo].unproven_freed.append(t)


def _dispatch_event(sim, tasks, errors, e):
    if e["val"]:
        t = sim.task(e)
        _check_arg(t, errors)
        sim.channels[t.fifo].check_no_unproven_free(t.var)
        tasks[t.var] = t
    elif e["start"]:
        _handle_start(sim, tasks, e["start"])
    elif e["wait"]:
        _handle_wait(sim, tasks, e["wait"])
    else:
        _handle_free(sim, tasks, e["free"])


def _check_core_end(sim, errors):
    for c in sim.core_list:
        if not c.at_header:
            errors.append(f"end of sequence: {sim.stuck()}")
            break
        if c.batches != sim.n_batches:
            errors.append(
                f"{c.name}: took {c.batches} header tiles, the segment has "
                f"{sim.n_batches}"
            )


def _check_end_state(sim, tasks, errors):
    left = [t for t in tasks.values() if t.started and not t.done]
    if left:
        errors.append(
            f"end of sequence with {len(left)} unfinished tasks. {sim.stuck()}"
        )
    unawaited = [
        t.var for t in tasks.values() if t.token and t.started and not t.awaited
    ]
    if unawaited:
        errors.append(
            f"end of sequence with {len(unawaited)} unawaited tasks: "
            + ", ".join(unawaited[:4])
        )
    unproven = [t.var for t in tasks.values() if t.freed and not t.proven]
    if unproven:
        errors.append(
            "end of sequence with freed tasks never proven complete: "
            + ", ".join(unproven[:4])
        )
    unused = [t.var for t in tasks.values() if not t.started]
    if unused:
        errors.append(
            f"{len(unused)} tasks configured, never started: " + ", ".join(unused[:4])
        )
    _check_core_end(sim, errors)
    full = [x.name for x in sim.splits + sim.joins if not x.empty()]
    full += [c.name for c in sim.core_list if c.a or c.b or c.c_n]
    if full:
        errors.append("end of sequence with objects left in " + ", ".join(full[:4]))


def _safe_subpath(root, *parts):
    base = os.path.realpath(root)
    target = os.path.realpath(os.path.join(base, *parts))
    if os.path.commonpath([base, target]) != base or not (
        target == base or target.startswith(base + os.sep)
    ):
        raise StreamError(f"path escapes {base}: {target}")
    return target


def _read_sequence_body(prj_root):
    seq_path = _safe_subpath(prj_root, SEQ_MLIR)
    with open(seq_path) as f:
        text = f.read()
    if "aie.runtime_sequence" not in text:
        raise StreamError("no runtime sequence")
    body = re.sub(r" loc\([^)]*\)", "", text[text.index("aie.runtime_sequence") :])
    body = re.sub(r"//[^\n]*", "", body)
    if re.search(r"aiex\.npu\.rtp_write|aiex\.set_lock", body):
        raise StreamError(
            "legacy RTP stream (rtp_write/set_lock): not supported, rebuild it"
        )
    return body


def check(prj, plan_obj, seg):
    """Problems found in the compiled segment `seg` under `prj` (a design.prj)."""
    _plan, npu_profiles = _backend()
    prj_root = os.path.realpath(prj)
    try:
        body = _read_sequence_body(prj_root)
        aie_path = _safe_subpath(prj_root, AIE_MLIR)
        with open(aie_path) as f:
            topo = Topology(f.read())
        prof = npu_profiles.profile(profile_key(topo.device))
        sim = Simulation(topo, plan_obj, seg, prof.queue_depth)
    except (StreamError, OSError, ValueError) as exc:
        return [str(exc)]
    errors = sim.errors
    tasks = {}
    try:
        for e in EVENT.finditer(body):
            _dispatch_event(sim, tasks, errors, e)
        sim.run()
    except StreamError as exc:
        return errors + [str(exc)]
    _check_end_state(sim, tasks, errors)
    return errors


# ---------------------------------------------------------------------------------


def _load_plan(model_path):
    _backend()
    import onnx

    from frigate_xdna.backends.xdna1 import plan_model

    return plan_model.build(
        plan_model.normalize(onnx.load(model_path)), plan_model.DEFAULT_TILE_M
    )


def main(work, model_path):
    work_root = os.path.realpath(work)
    model_real = os.path.realpath(model_path)
    plan_obj = _load_plan(model_real)
    names = {f"seg{a}_{b}": (a, b) for a, b in plan_obj.segments}
    if not names:
        raise SystemExit("plan has no segments")
    missing = [
        seg
        for name, seg in names.items()
        if not os.path.exists(_safe_subpath(work_root, name, DESIGN_PRJ, SEQ_MLIR))
    ]
    if missing:
        raise SystemExit(f"no compiled stream for segments {missing} under {work_root}")
    bad = 0
    for name, seg in names.items():
        prj = _safe_subpath(work_root, name, DESIGN_PRJ)
        errors = check(prj, plan_obj, seg)
        bad += len(errors)
        print(f"{name:12s} {seg[1] - seg[0]:3d} layers, {len(errors)} problems")
        for line in errors[:3]:
            print("   ", line)
    entries = sorted(os.listdir(work_root)) if os.path.isdir(work_root) else []
    extra = [
        d
        for d in entries
        if d not in names
        and (
            SEG_DIR.match(d)
            or os.path.exists(_safe_subpath(work_root, d, DESIGN_PRJ, SEQ_MLIR))
        )
    ]
    if extra:
        bad += len(extra)
        print(f"segments not in the plan: {', '.join(extra)}")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: check_stream.py WORKDIR MODEL.onnx")
    sys.exit(main(sys.argv[1], sys.argv[2]))
