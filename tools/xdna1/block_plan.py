"""Plan for the 80x80 RepNCSPELAN4 block of the target model (`/m/model.2`): four conv layers on the shared-border level.

  model.1 output X (64ch) --cv1 1x1 64->64--> Y (64) = [Y0 | Y1] ; cv2 3x3 on Y1 (32->32) -> a ; cv3 3x3 on a (32->32) -> b ;
  concat [Y0 | Y1 | a | b] (128ch) -> cv4 1x1 128->64.
The concat is a slot region (pixel pitch 128): Y at channels 0..63 (so the Y1 slice is a channel range of Y), a at 64..95, b at 96..127; X and the output are own regions
of pitch 64. Every layer drains its real width and sends pad-only tiles to the sink (N is padded to 128 = 4 columns x 32).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan  # noqa: E402

LEVEL = 80
LAY = "shr"


def model2_plan(m=128):
    pix = plan.pix_count(LEVEL, LAY, m)
    IN, CAT = 0, pix * 64
    OUT = CAT + pix * 128
    SINK = OUT + pix * 64
    n_pad = 128
    kinds = [("p", 64, 64, IN, 64, 0, CAT, 128, 0),      # cv1: 1x1 64 -> 64 : X -> CAT[0:64]
             ("t", 32, 32, CAT, 128, 32, CAT, 128, 64),  # cv2: 3x3 on CAT[32:64] (the Y1 slice) -> CAT[64:96]
             ("t", 32, 32, CAT, 128, 64, CAT, 128, 96),  # cv3: 3x3 on CAT[64:96] -> CAT[96:128]
             ("p", 128, 64, CAT, 128, 0, OUT, 64, 0)]    # cv4: 1x1 on CAT[0:128] -> OUT
    specs, woff = [], 0
    for kind, cin, nreal, ib, ip, ic, ob, op, oc in kinds:
        specs.append(plan.LayerSpec(kind, LEVEL, cin, n_pad, 1, 1, ib, ip, ic, ob, op, oc, woff, nreal, LAY))
        woff += (specs[-1].K + 32) * n_pad
    return dict(specs=specs, pix=pix, IN=IN, CAT=CAT, OUT=OUT, SINK=SINK, a_elems=4096, w_elems=woff, act_elems=SINK + 4 * m * 32, m=m)


if __name__ == "__main__":
    p = model2_plan()
    print(plan.table_str(p["specs"]), p["a_elems"], p["w_elems"], p["act_elems"], p["SINK"])
