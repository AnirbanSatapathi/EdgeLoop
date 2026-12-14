def iou(a: list[float], b: list[float]) -> float:
    """a, b = [x1, y1, x2, y2] in pixels. Return 0.0..1.0."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def match_frame(
    preds: list[dict],  # each: {"class_id": int, "confidence": float, "xyxy": [..]}
    gts: list[dict],  # each: {"class_id": int, "xyxy": [..]}
    iou_thr: float = 0.5,
) -> list[bool]:
    """Return is_tp for each pred, in the SAME order as preds."""
    is_tp = [False] * len(preds)
    matched_gt: set[int] = set()
    order = sorted(
        range(len(preds)), key=lambda i: preds[i]["confidence"], reverse=True
    )
    for idx in order:
        p = preds[idx]
        best_iou = 0.0
        best_gt = -1

        for g_idx, g in enumerate(gts):
            if g_idx in matched_gt or g["class_id"] != p["class_id"]:
                continue
            val = iou(p["xyxy"], g["xyxy"])
            if val > best_iou:
                best_iou = val
                best_gt = g_idx
        if best_gt != -1 and best_iou >= iou_thr:
            matched_gt.add(best_gt)
            is_tp[idx] = True
    return is_tp


def tp_rate_by_bin(
    confs: list[float], is_tp: list[bool], edges: list[float]
) -> list[dict]:
    """edges e.g. [0.0, 0.1, 0.2, ..., 1.0] -> one row per bin:
    {"lo": 0.1, "hi": 0.2, "n": 812, "tp": 301, "tp_rate": 0.37}"""
    if len(confs) != len(is_tp):
        raise ValueError(
            f"confs and is_tp must have the same length ({len(confs)} != {len(is_tp)})"
        )

    rows: list[dict] = []
    last_idx = len(edges) - 2

    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        is_last = i == last_idx

        n = 0
        tp = 0
        for conf, hit in zip(confs, is_tp):
            in_bin = (lo <= conf <= hi) if is_last else (lo <= conf < hi)
            if in_bin:
                n += 1
                if hit:
                    tp += 1

        rows.append(
            {
                "lo": lo,
                "hi": hi,
                "n": n,
                "tp": tp,
                "tp_rate": (tp / n) if n > 0 else None,
            }
        )

    return rows
