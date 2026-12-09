"""Frigate-style single-tensor YOLO post-processing (threshold, centre-box -> corner,
NMS); the same logic as the apple-silicon-detector repo (MIT).
"""

import numpy as np


def post_process_nms_yolo(predictions, width, height, thr=0.4):
    import cv2  # lazy: eval/bench only; the serving worker must not need OpenCV

    p = np.squeeze(predictions)
    if p.shape[0] < p.shape[1]:
        p = p.T
    scores = np.max(p[:, 4:], axis=1)
    p = p[scores > thr, :]
    scores = scores[scores > thr]
    class_ids = np.argmax(p[:, 4:], axis=1)
    b = p[:, :4]
    xyxy = np.stack(
        [
            b[:, 0] - b[:, 2] / 2,
            b[:, 1] - b[:, 3] / 2,
            b[:, 0] + b[:, 2] / 2,
            b[:, 1] + b[:, 3] / 2,
        ],
        axis=1,
    )
    det = np.zeros((20, 6), np.float32)
    idx = cv2.dnn.NMSBoxes(xyxy, scores, score_threshold=thr, nms_threshold=0.4)
    for i, (bb, sc, cl) in enumerate(zip(xyxy[idx], scores[idx], class_ids[idx])):
        if i == 20:
            break
        det[i] = [cl, sc, bb[1] / height, bb[0] / width, bb[3] / height, bb[2] / width]
    return det


def iou(a, b):
    y1, x1 = max(a[0], b[0]), max(a[1], b[1])
    y2, x2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, y2 - y1) * max(0, x2 - x1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_stats(ref, test):
    """Per reference detection: best same-class IoU and abs score delta."""
    ious, ds = [], []
    for c, s, b in ref:
        cand = [(iou(b, b2), s2) for c2, s2, b2 in test if c2 == c]
        best, bs = max(cand) if cand else (0.0, None)
        ious.append(best)
        ds.append(abs(s - bs) if bs is not None else 1.0)
    return ious, ds


def dets(out, thr):
    d = post_process_nms_yolo(out, 320, 320, 0.3 if thr < 0.4 else 0.4)
    return [(int(r[0]), float(r[1]), r[2:6].copy()) for r in d if r[1] >= thr]
