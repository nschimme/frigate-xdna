"""Peak summed RSS of a process tree (root PID and all descendants).

Sampled from /proc until the root exits or SECONDS elapse. Sums VmRSS, so shared pages
count once per process (an upper bound).

usage: rss_peak.py ROOT_PID [SECONDS] [OUTFILE]
Rewrites OUTFILE on every new peak and prints the peak in MiB and process count.
"""

import os
import sys
import time


def tree(root):
    kids, pids = {}, []
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open(f"/proc/{d}/stat") as fp:
                    st = fp.read()
                fields = st[st.rindex(")") + 2 :].split()
                kids.setdefault(int(fields[1]), []).append(int(d))
            except OSError:
                pass
    stack = [root]
    while stack:
        p = stack.pop()
        pids.append(p)
        stack += kids.get(p, [])
    return pids


def rss_kb(pid):
    try:
        with open(f"/proc/{pid}/status") as fp:
            for line in fp:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


root = int(sys.argv[1])
limit = float(sys.argv[2]) if len(sys.argv) > 2 else 3600
out = sys.argv[3] if len(sys.argv) > 3 else None
peak, npeak, t0 = 0, 0, time.time()
while os.path.exists(f"/proc/{root}") and time.time() - t0 < limit:
    ps = tree(root)
    tot = sum(rss_kb(p) for p in ps)
    if tot > peak:
        peak, npeak = tot, len(ps)
        if out:
            with open(out, "w") as fp:
                fp.write(
                    f"peak summed RSS {peak / 1024:.0f} MiB over {npeak} processes\n"
                )
    time.sleep(0.05)
print(f"peak summed RSS {peak / 1024:.0f} MiB over {npeak} processes")
