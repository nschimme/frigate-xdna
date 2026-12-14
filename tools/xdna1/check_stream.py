"""Check compiled XDNA1 segments for two ways a runtime sequence can hang. No device.

usage: check_stream.py WORKDIR [MODEL.onnx]
    (WORKDIR holds seg*/design.prj, as compile_model writes them)

Per column and layer:
- amounts: in legacy RTP builds, the shim sends and drains what the cores' RTPs
  request; in Zero-RTP builds, checks batch header tiles (ceil((b - a) / 39)
  tiles of 1024 elements per column) and, when MODEL.onnx is given, exact A/B/C
  element totals per shim/column across layers [a, b).
- queues: a push to a full (4 entry) task queue blocks the sequence until the
  column makes progress, which needs the weights of its oldest unfinished step.
  A push that can block while that step has no weight fill queued is an error.
"""

import glob
import os
import re
import sys

QUEUE_DEPTH = 4
M, K, N, ROWS = 64, 32, 32, 4
STRIP = M + 4
HDR_SLOTS = 39
COLS = 4  # every supported device profile (npu_profiles.check_supported)

EVENT = re.compile(
    r"(?P<val>%\w+) = aiex\.dma_configure_task_for @(?P<ch>[ABC])_L\dL\d_(?P<col>\d)"
    r"\w* \{(?P<bd>.*?)aie\.end\s*\}(?P<attr> \{[^}]*\})?"
    r"|aiex\.dma_start_task\((?P<start>%\w+)\)"
    r"|aiex\.dma_await_task\((?P<wait>%\w+)\)"
    r"|aiex\.npu\.rtp_write\(@rtp_0_(?P<rcol>\d), (?P<idx>\d+), (?P<rv>%?[\w-]+)"
    r"|(?P<lock>aiex\.set_lock)\(",
    re.S,
)
SEG_DIR = re.compile(r"^seg(\d+)_(\d+)$")


def _seg_from_path(path):
    seg_dir = os.path.basename(os.path.dirname(os.path.dirname(path)))
    m = SEG_DIR.match(seg_dir)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _fed(step, col, is_2x2):
    """A queued C drain can only finish once all its inputs are queued: a push
    or await that blocks before then never returns. In 2x2 mode each A shim of
    the pair carries half the rows."""
    shims = {2 * (col // 2), 2 * (col // 2) + 1} if is_2x2 else {col}
    return bool(step.get("B")) and shims <= step.get("A_from", set())


def check(path, seg_specs=None, seg=None):
    if seg is None:
        seg = _seg_from_path(path)
    text = open(path).read()
    body = re.sub(r" loc\([^)]*\)", "", text[text.index("aie.runtime_sequence") :])
    const = dict(re.findall(r"(%[\w-]+) = arith\.constant (-?\d+) ", text))
    tasks, rtp, errors = {}, {}, []
    steps = {}  # col: unfinished steps, oldest first, each {channel: pushes}
    layers = []  # legacy RTP builds: ({col: rtp values}, {(col, channel): elements})
    hdr_in_flight = {}  # col: set of batch-header task names awaiting dma_await_task
    hdr_count = {}  # col: count of batch-header B fills
    sent_total = {}  # (shim_idx, ch): total elements transferred
    saw_rtp = False
    in_setup = False
    is_2x2 = "@A_L3L2_0" in text and "A_L2L1_p0" in text
    for e in EVENT.finditer(body):
        if e["val"]:
            length = int(re.search(r"len = (\d+)", e["bd"])[1])
            rep = re.search(r"repeat_count = (\d+)", e["attr"] or "")
            tasks[e["val"]] = (
                e["ch"],
                int(e["col"]),
                length * (int(rep[1]) + 1 if rep else 1),
            )
        elif e["rcol"] is not None:
            saw_rtp = True
            v = e["rv"]
            rtp.setdefault(int(e["rcol"]), {})[int(e["idx"])] = int(const.get(v, v))
        elif e["lock"]:
            saw_rtp = True
            if not in_setup:
                layers.append(({c: dict(v) for c, v in rtp.items()}, {}))
                in_setup = True
            else:  # later barriers of the same layer may follow more RTP writes
                layers[-1] = ({c: dict(v) for c, v in rtp.items()}, layers[-1][1])
        elif e["start"]:
            in_setup = False
            tvar = e["start"]
            ch, col, n = tasks[tvar]
            sent_total[(col, ch)] = sent_total.get((col, ch), 0) + n
            if layers:
                sent = layers[-1][1]
                sent[(col, ch)] = sent.get((col, ch), 0) + n
            todo = steps.setdefault(col, [])
            if not saw_rtp and ch == "B" and not todo:
                if hdr_in_flight.get(col):
                    errors.append(f"col {col}: overlapping header B fill")
                if n != K * N:
                    errors.append(
                        f"col {col}: header B fill has {n} elems, expected {K * N}"
                    )
                hdr_in_flight.setdefault(col, set()).add(tvar)
                hdr_count[col] = hdr_count.get(col, 0) + 1
                continue
            if hdr_in_flight.get(col):
                errors.append(
                    f"col {col}: layer {ch} push while header B tile still in flight"
                )
            if ch == "C":
                if not todo or todo[-1].get("B"):
                    todo.append({})
                queued = sum(step.get("C", 0) for step in todo)
                if queued >= QUEUE_DEPTH and not _fed(todo[0], col, is_2x2):
                    layer_tag = len(layers) - 1 if layers else "seq"
                    errors.append(f"layer {layer_tag} col {col}: C push blocks")
                todo[-1]["C"] = todo[-1].get("C", 0) + 1
            elif ch == "B":
                if not todo:
                    errors.append(f"col {col}: B push with no open step")
                    continue
                queued = sum(step.get("B", 0) for step in todo)
                if queued >= QUEUE_DEPTH and not _fed(todo[0], col, is_2x2):
                    layer_tag = len(layers) - 1 if layers else "seq"
                    errors.append(f"layer {layer_tag} col {col}: B push blocks")
                todo[-1]["B"] = todo[-1].get("B", 0) + 1
            else:  # ch == "A"
                if is_2x2:
                    pair = col // 2
                    pair_cols = [
                        c for c in (2 * pair, 2 * pair + 1) if steps.get(c)
                    ]
                    for c in pair_cols:
                        ptodo = steps[c]
                        if not ptodo[-1].get("B"):
                            errors.append(
                                f"A shim {col} (pair {pair}): push before col {c} B"
                            )
                    # Wait: only check blocked oldest B on pair_cols when queue grows
                    if any(
                        not steps[c][0].get("B")
                        and sum(s.get("A", 0) for s in steps[c]) >= QUEUE_DEPTH
                        for c in pair_cols
                    ):
                        errors.append(f"A shim {col}: A push blocks without oldest B")
                    for c in pair_cols:
                        steps[c][-1]["A"] = steps[c][-1].get("A", 0) + 1
                        steps[c][-1].setdefault("A_from", set()).add(col)
                else:
                    if not todo:
                        errors.append(f"col {col}: A push with no open step")
                        continue
                    queued = sum(step.get("A", 0) for step in todo)
                    if queued >= QUEUE_DEPTH and not todo[0].get("B"):
                        layer_tag = len(layers) - 1 if layers else "seq"
                        errors.append(f"layer {layer_tag} col {col}: A push blocks")
                    todo[-1]["A"] = todo[-1].get("A", 0) + 1
                    todo[-1].setdefault("A_from", set()).add(col)
        elif e["wait"]:
            tvar = e["wait"]
            ch, col, _ = tasks[tvar]
            if tvar in hdr_in_flight.get(col, ()):
                hdr_in_flight[col].remove(tvar)
            elif ch == "A":
                # an awaited A batch completes only if the cores can consume it
                pair = [2 * (col // 2), 2 * (col // 2) + 1] if is_2x2 else [col]
                if any(steps.get(c) and not steps[c][-1].get("B") for c in pair):
                    errors.append(f"A shim {col}: await before the step's B fill")
            elif ch == "C" and steps.get(col):
                # Pop only once all C drains for the oldest step are awaited
                front = steps[col][0]
                if not _fed(front, col, is_2x2):
                    errors.append(f"col {col}: C await before its inputs are queued")
                front["C"] = front.get("C", 1) - 1
                if front["C"] <= 0:
                    steps[col].pop(0)

    for col, todo in sorted(steps.items()):
        if todo:
            errors.append(f"col {col}: {len(todo)} unawaited C steps at end of stream")
    for col, pending in sorted(hdr_in_flight.items()):
        if pending:
            errors.append(f"col {col}: {len(pending)} unawaited header B tiles at end")

    if saw_rtp:
        for i, (state, sent) in enumerate(layers):
            for col, v in sorted(state.items()):
                if 11 not in v:  # a build without dx windows: queues only
                    continue
                n_chunks, blocks, rn, kind_code = v[0], v[1], v[2], v[11]
                a_passes = (rn + 3) // 4
                strips_per_pass = n_chunks * (
                    1 if kind_code == 0 else (3 if kind_code == 1 else 6)
                )
                k_tiles = n_chunks * (1 if kind_code == 0 else 9)
                want = {
                    "A": blocks * a_passes * strips_per_pass * ROWS * STRIP * K,
                    "B": blocks * rn * (k_tiles + 1) * K * N,
                    "C": blocks * rn * ROWS * M * N,
                }
                for ch, n in want.items():
                    if sent.get((col, ch), 0) != n:
                        errors.append(
                            f"layer {i} col {col}: {ch} sends {sent.get((col, ch), 0)},"
                            f" cores take {n}"
                        )
        n_layers = len(layers)
    else:
        n_layers = (seg[1] - seg[0]) if seg else 0
        if seg is not None:
            want_batches = -(-(seg[1] - seg[0]) // HDR_SLOTS)
            for col in range(COLS):
                if hdr_count.get(col, 0) != want_batches:
                    errors.append(
                        f"col {col}: sent {hdr_count.get(col, 0)} header tiles,"
                        f" expected {want_batches}"
                    )
        if seg_specs is not None:
            from frigate_xdna.backends.xdna1 import plan

            want_tot = {}
            for sp in seg_specs:
                _g, _ng, sched, pair_passes = plan.pair_schedule(sp, M, N, COLS)
                k_tiles = sp.K // K
                strips_per_pass = (sp.Cin // K) * (
                    1 if sp.kind == "p" else (3 if sp.kind == "t" else 6)
                )
                for col, (_gr, _lc, rn_col, my_m_blks) in enumerate(sched):
                    if my_m_blks > 0 and rn_col > 0:
                        want_tot[(col, "B")] = (
                            want_tot.get((col, "B"), 0)
                            + my_m_blks * rn_col * (k_tiles + 1) * K * N
                        )
                        want_tot[(col, "C")] = (
                            want_tot.get((col, "C"), 0)
                            + my_m_blks * rn_col * ROWS * M * N
                        )
                if is_2x2:
                    for p in range(2):
                        p_mbs = sched[2 * p][3]
                        if p_mbs > 0 and pair_passes[p] > 0:
                            a_elems = (
                                p_mbs * pair_passes[p] * strips_per_pass * 2 * STRIP * K
                            )
                            want_tot[(2 * p, "A")] = (
                                want_tot.get((2 * p, "A"), 0) + a_elems
                            )
                            want_tot[(2 * p + 1, "A")] = (
                                want_tot.get((2 * p + 1, "A"), 0) + a_elems
                            )
                else:
                    for col, (_gr, _lc, rn_col, my_m_blks) in enumerate(sched):
                        if my_m_blks > 0 and rn_col > 0:
                            a_passes = (rn_col + 3) // 4
                            want_tot[(col, "A")] = want_tot.get((col, "A"), 0) + (
                                my_m_blks * a_passes * strips_per_pass
                                * ROWS * STRIP * K
                            )
            for col in range(COLS):
                want_tot[(col, "B")] = (
                    want_tot.get((col, "B"), 0) + hdr_count.get(col, 0) * K * N
                )
            for col in range(COLS):
                for ch in ("A", "B", "C"):
                    got = sent_total.get((col, ch), 0)
                    want = want_tot.get((col, ch), 0)
                    if got != want:
                        errors.append(
                            f"col {col}: {ch} sends {got}, plan expects {want}"
                        )
    return n_layers, errors


def _load_plan(model_path):
    try:
        from frigate_xdna.backends.xdna1 import plan_model
    except ImportError:
        src = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "src")
        )
        sys.path.insert(0, src)
        from frigate_xdna.backends.xdna1 import plan_model

    import onnx

    return plan_model.build(plan_model.normalize(onnx.load(model_path)), M)


def main(work, model_path=None):
    P = _load_plan(model_path) if model_path else None
    paths = sorted(glob.glob(os.path.join(work, "**", "seg*"), recursive=True))
    bad = 0
    checked = set()
    for d in paths:
        mlir = os.path.join(d, "design.prj", "input_with_addresses.mlir")
        if not os.path.exists(mlir):
            continue
        seg = _seg_from_path(mlir)
        seg_specs = (
            [layer.spec for layer in P.layers[seg[0] : seg[1]]]
            if P is not None and seg is not None
            else None
        )
        n, errors = check(mlir, seg_specs=seg_specs, seg=seg)
        checked.add(seg)
        bad += len(errors)
        print(f"{os.path.basename(d):12s} {n:3d} layers, {len(errors)} problems")
        for line in errors[:3]:
            print("   ", line)
    if not checked:
        raise SystemExit(f"no compiled streams under {work}")
    missing = sorted(set(P.segments) - checked) if P is not None else []
    if missing:
        raise SystemExit(f"no compiled stream for segments {missing} under {work}")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: check_stream.py WORKDIR [MODEL.onnx]")
    sys.exit(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None))
