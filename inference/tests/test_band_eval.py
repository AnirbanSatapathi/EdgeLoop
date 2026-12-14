import pytest

from inference.band_eval import iou, match_frame, tp_rate_by_bin


def test_iou_identical() -> None:
    box = [10.0, 20.0, 50.0, 80.0]
    assert iou(box, box) == pytest.approx(1.0)


def test_iou_disjoint() -> None:
    a = [0.0, 0.0, 10.0, 10.0]
    b = [20.0, 20.0, 30.0, 30.0]
    assert iou(a, b) == 0.0


def test_iou_half_overlap() -> None:
    a = [0.0, 0.0, 10.0, 10.0]
    b = [5.0, 0.0, 15.0, 10.0]
    assert iou(a, b) == pytest.approx(1.0 / 3.0)


def _p(cls: int, conf: float, xyxy: list[float]) -> dict:
    return {"class_id": cls, "confidence": conf, "xyxy": xyxy}


def _g(cls: int, xyxy: list[float]) -> dict:
    return {"class_id": cls, "xyxy": xyxy}


def test_match_duplicate_preds_higher_conf_wins() -> None:
    box = [0.0, 0.0, 10.0, 10.0]
    # low-conf pred listed FIRST: checks output keeps input order
    preds = [_p(0, 0.4, box), _p(0, 0.9, box)]
    assert match_frame(preds, [_g(0, box)]) == [False, True]


def test_match_wrong_class_is_fp() -> None:
    box = [0.0, 0.0, 10.0, 10.0]
    assert match_frame([_p(1, 0.9, box)], [_g(0, box)]) == [False]


def test_match_no_gt_all_fp() -> None:
    preds = [_p(0, 0.9, [0.0, 0.0, 10.0, 10.0]), _p(0, 0.5, [5.0, 5.0, 9.0, 9.0])]
    assert match_frame(preds, []) == [False, False]


def test_match_below_iou_thr_is_fp() -> None:
    # IoU = 1/3 (same as test_iou_half) < 0.5
    preds = [_p(0, 0.9, [0.0, 0.0, 10.0, 10.0])]
    assert match_frame(preds, [_g(0, [5.0, 0.0, 15.0, 10.0])]) == [False]
    assert match_frame(preds, [_g(0, [5.0, 0.0, 15.0, 10.0])], iou_thr=0.3) == [True]


def test_match_no_preds() -> None:
    assert match_frame([], [_g(0, [0.0, 0.0, 1.0, 1.0])]) == []


def test_tp_rate_by_bin_two_bins() -> None:
    edges = [0.0, 0.5, 1.0]
    confs = [0.2, 0.8]
    is_tp = [False, True]

    rows = tp_rate_by_bin(confs, is_tp, edges)

    assert len(rows) == 2
    assert rows[0] == {"lo": 0.0, "hi": 0.5, "n": 1, "tp": 0, "tp_rate": 0.0}
    assert rows[1] == {"lo": 0.5, "hi": 1.0, "n": 1, "tp": 1, "tp_rate": 1.0}


def test_tp_rate_by_bin_conf_one_in_last_bin() -> None:
    edges = [0.0, 0.5, 1.0]
    rows = tp_rate_by_bin([1.0], [True], edges)

    assert rows[0]["n"] == 0
    assert rows[1] == {"lo": 0.5, "hi": 1.0, "n": 1, "tp": 1, "tp_rate": 1.0}


def test_tp_rate_by_bin_empty_bin_is_none() -> None:
    edges = [0.0, 0.5, 1.0]
    rows = tp_rate_by_bin([0.8], [True], edges)

    assert rows[0] == {"lo": 0.0, "hi": 0.5, "n": 0, "tp": 0, "tp_rate": None}
    assert rows[1]["tp_rate"] == 1.0


def test_tp_rate_by_bin_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError):
        tp_rate_by_bin([0.2, 0.8], [True], [0.0, 0.5, 1.0])
