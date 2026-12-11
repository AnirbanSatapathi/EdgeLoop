import json
import os
from pathlib import Path
from typing import Any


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
