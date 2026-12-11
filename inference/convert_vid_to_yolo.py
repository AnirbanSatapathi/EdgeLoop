"""Convert VisDrone2019-VID (sequences + per-sequence annotations) to flat YOLO folders.

Output layout (what Ultralytics expects):
    <out>/images/<seq>_<frame>.jpg
    <out>/labels/<seq>_<frame>.txt   one line per box: cls xc yc w h (normalized 0-1)
"""

import argparse
import os
import shutil
from collections import defaultdict
from pathlib import Path

import cv2


def to_yolo_line(
    left: int, top: int, w: int, h: int, category: int, img_w: int, img_h: int
) -> str | None:
    """One VisDrone box -> one YOLO label line, or None if the box is dropped."""
    if category in (0, 11):  # 0 = ignored region, 11 = "others"
        return None
    # clip box edges to the image first, then compute center/size
    x1, y1 = max(0, left), max(0, top)
    x2, y2 = min(img_w, left + w), min(img_h, top + h)
    if x2 <= x1 or y2 <= y1:
        return None
    xc = (x1 + x2) / 2 / img_w
    yc = (y1 + y2) / 2 / img_h
    nw = (x2 - x1) / img_w
    nh = (y2 - y1) / img_h
    return f"{category - 1} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}"  # 1..10 -> 0..9


def link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink (no extra disk, no admin on NTFS); copy if linking fails."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def convert_sequence(
    seq_dir: Path, ann_file: Path, out_img_dir: Path, out_lbl_dir: Path
) -> tuple[int, int]:
    """Convert one sequence. Returns (frames_written, boxes_written)."""
    seq_name = seq_dir.name
    frame_paths = sorted(seq_dir.glob("*.jpg"))
    if not frame_paths:
        return 0, 0
    sample = cv2.imread(str(frame_paths[0]))
    if sample is None:
        raise RuntimeError(f"Failed to read {frame_paths[0]}")
    img_h, img_w = sample.shape[:2]  # all frames of one sequence share a size

    boxes_by_frame: dict[int, list[str]] = defaultdict(list)
    if not ann_file.exists():
        raise FileNotFoundError(f"Missing annotation file: {ann_file}")
    with open(ann_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [int(x) for x in line.split(",")[:10]]
            frame_idx, _tid, left, top, w, h, score, category, _trunc, _occ = parts
            if score == 0:  # score 0 = region to ignore in eval
                continue
            yolo = to_yolo_line(left, top, w, h, category, img_w, img_h)
            if yolo is not None:
                boxes_by_frame[frame_idx].append(yolo)

    frames, boxes = 0, 0
    for frame_path in frame_paths:
        frame_idx = int(frame_path.stem)  # 0000001.jpg -> 1 (1-indexed, matches ann)
        stem = f"{seq_name}_{frame_path.stem}"  # prefix: frame names repeat per seq
        dst_img = out_img_dir / f"{stem}{frame_path.suffix}"
        if not dst_img.exists():
            link_or_copy(frame_path, dst_img)
        lines = boxes_by_frame.get(frame_idx, [])
        (out_lbl_dir / f"{stem}.txt").write_text(
            "".join(f"{ln}\n" for ln in lines), encoding="utf-8"
        )
        frames += 1
        boxes += len(lines)
    return frames, boxes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vid-root",
        default="data/visdrone_vid/VisDrone2019-VID-val",
        help="Folder holding sequences/ and annotations/",
    )
    parser.add_argument("--out-dir", default="data/visdrone_vid_yolo/val")
    args = parser.parse_args()

    vid_root = Path(args.vid_root)
    out_images = Path(args.out_dir) / "images"
    out_labels = Path(args.out_dir) / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    total_frames, total_boxes = 0, 0
    for seq_dir in sorted(p for p in (vid_root / "sequences").iterdir() if p.is_dir()):
        n_frames, n_boxes = convert_sequence(
            seq_dir=seq_dir,
            ann_file=vid_root / "annotations" / f"{seq_dir.name}.txt",
            out_img_dir=out_images,
            out_lbl_dir=out_labels,
        )
        print(f"{seq_dir.name}: {n_frames} frames, {n_boxes} boxes")
        total_frames += n_frames
        total_boxes += n_boxes
    print(f"Total: {total_frames} frames, {total_boxes} boxes -> {args.out_dir}")


if __name__ == "__main__":
    main()
