import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def load_frames(source_dir: str | Path) -> list[Path]:
    "Return sorted images paths from a sequence folder"
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    src = Path(source_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Source dir not found: {src}")
    return sorted(p for p in src.iterdir() if p.suffix.lower() in valid_exts)


def split_by_conf(
    xyxy_list: list[list[float]],
    conf_list: list[float],
    cls_list: list[float],
    names: dict[int, str],
    low: float,
    high: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    keep: list[dict[str, Any]] = []
    flag: list[dict[str, Any]] = []
    for box, conf, cls_id in zip(xyxy_list, conf_list, cls_list):
        cid = int(cls_id)
        record = {
            "class_id": cid,
            "class_name": names.get(cid, str(cid)),
            "confidence": round(float(conf), 4),
            "xyxy": [round(float(v), 2) for v in box],
        }
        if conf >= high:
            keep.append(record)
        elif low <= conf < high:
            flag.append(record)
    return keep, flag


def write_atomic(target_path: Path, payload: dict[str, Any]) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, target_path)


def sha256_prefix(path: str | Path, n: int = 12) -> str:
    "Short SHA-256 of the weights file, so each record names the exact model."
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def get_hardware_name(device_arg: str) -> str:
    if device_arg.lower() != "cpu" and torch.cuda.is_available():
        idx = int(device_arg) if device_arg.isdigit() else 0
        return f"GPU ({torch.cuda.get_device_name(idx)})"
    cpu_name = platform.processor() or platform.machine() or "CPU"
    return f"CPU ({cpu_name})"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO sequence inference with low-conf flagging."
    )
    parser.add_argument(
        "--source", required=True, help="Path to sequence folder of frames"
    )
    parser.add_argument("--weights", required=True, help="Path to YOLO .pt weights")
    parser.add_argument(
        "--device", default="0", help="Device: 'cpu' or GPU index like '0'"
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument(
        "--low", type=float, default=0.10, help="Lower confidence bound for flagging"
    )
    parser.add_argument(
        "--high",
        type=float,
        default=0.50,
        help="High confidence threshold (keep vs flag)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Number of initial warmup frames to skip in metrics",
    )
    parser.add_argument(
        "--out", required=True, help="Output directory for flagged JSON records"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames = load_frames(args.source)
    if not frames:
        raise RuntimeError(f"No images found {args.source}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    hw_name = get_hardware_name(args.device)
    model = YOLO(args.weights)
    weights_sha = sha256_prefix(args.weights)

    e2e_times_ms: list[float] = []
    infer_times_ms: list[float] = []
    total_flagged_boxes = 0

    for idx, frame_path in enumerate(frames):
        t0 = time.perf_counter()
        img = cv2.imread(str(frame_path))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        results = model.predict(
            img,
            conf=args.low,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
            stream=False,
        )
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            xyxy: list[list[float]] = []
            confs: list[float] = []
            clss: list[float] = []
        else:
            xyxy = boxes.xyxy.cpu().tolist()
            confs = boxes.conf.cpu().tolist()
            clss = boxes.cls.cpu().tolist()

        keep, flag = split_by_conf(
            xyxy_list=xyxy,
            conf_list=confs,
            cls_list=clss,
            names=model.names,
            low=args.low,
            high=args.high,
        )

        if flag:
            total_flagged_boxes += len(flag)
            payload = {
                "schema_version": 1,
                "frame_index": idx,
                "frame_name": frame_path.name,
                "image_path": str(frame_path.resolve()),
                "image_wh": [img_w, img_h],
                "box_format": "xyxy_pixels",
                "weights": Path(args.weights).name,
                "weights_sha256": weights_sha,
                "thresholds": {"low": args.low, "high": args.high},
                "flagged_boxes": flag,
                "kept_count": len(keep),
            }
            write_atomic(out_dir / f"{frame_path.stem}.json", payload)

        t1 = time.perf_counter()
        e2e_times_ms.append((t1 - t0) * 1000.0)
        infer_times_ms.append(float(result.speed["inference"]))
    valid_e2e = (
        e2e_times_ms[args.warmup :] if len(e2e_times_ms) > args.warmup else e2e_times_ms
    )
    valid_inf = (
        infer_times_ms[args.warmup :]
        if len(infer_times_ms) > args.warmup
        else infer_times_ms
    )

    e2e_p50 = float(np.percentile(valid_e2e, 50))
    e2e_p95 = float(np.percentile(valid_e2e, 95))
    inf_p50 = float(np.percentile(valid_inf, 50))
    inf_p95 = float(np.percentile(valid_inf, 95))
    mean_e2e_s = float(np.mean(valid_e2e)) / 1000.0
    fps = (1.0 / mean_e2e_s) if mean_e2e_s > 0 else 0.0

    print(f"Device:        {hw_name}")
    print(
        f"Frames:        {len(e2e_times_ms)} total ({len(valid_e2e)} measured after {args.warmup} warmup)"
    )
    print(
        f"End-to-End:    p50 = {e2e_p50:.2f} ms | p95 = {e2e_p95:.2f} ms | FPS = {fps:.1f}"
    )
    print(f"Model-Only:    p50 = {inf_p50:.2f} ms | p95 = {inf_p95:.2f} ms")
    print(f"Flagged Boxes: {total_flagged_boxes}")


if __name__ == "__main__":
    main()
