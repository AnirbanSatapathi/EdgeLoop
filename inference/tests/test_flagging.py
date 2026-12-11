import json
from pathlib import Path

import pytest

from inference.flagging import split_by_conf, write_atomic


def test_split_by_conf_band() -> None:
    boxes = [[0.0, 0.0, 10.0, 10.0], [10.0, 10.0, 20.0, 20.0], [20.0, 20.0, 30.0, 30.0]]
    confs = [0.05, 0.30, 0.90]
    clss = [0, 0, 0]
    names = {0: "car"}

    keep, flag = split_by_conf(boxes, confs, clss, names, low=0.10, high=0.50)
    assert len(keep) == 1
    assert keep[0]["confidence"] == 0.90

    assert len(flag) == 1
    assert flag[0]["confidence"] == 0.30


@pytest.mark.parametrize(
    ("conf", "expected_keep", "expected_flag"),
    [(0.10, 0, 1), (0.50, 1, 0)],
)
def test_split_by_conf_edges(
    conf: float, expected_keep: int, expected_flag: int
) -> None:
    boxes = [[1.0, 2.0, 3.0, 4.0]]
    keep, flag = split_by_conf(boxes, [conf], [0], {0: "car"}, low=0.10, high=0.50)

    assert len(keep) == expected_keep
    assert len(flag) == expected_flag


def test_write_atomic(tmp_path: Path) -> None:
    target = tmp_path / "frame_0001.json"
    payload = {
        "frame_index": 1,
        "flagged_boxes": [{"class_name": "car", "confidence": 0.3}],
    }

    write_atomic(target, payload)

    assert target.exists()
    assert json.loads(target.read_text(encoding="utf-8")) == payload
    assert list(tmp_path.glob("*.tmp")) == []
