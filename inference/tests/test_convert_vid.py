import pytest

pytest.importorskip("cv2")  # CI has no opencv; this test runs locally

from inference.convert_vid_to_yolo import to_yolo_line


def test_box_inside_image() -> None:
    # 100x50 image, box at (10,10) size 20x10, VisDrone car = 4 -> YOLO 3
    assert (
        to_yolo_line(10, 10, 20, 10, 4, 100, 50)
        == "3 0.200000 0.300000 0.200000 0.200000"
    )


def test_box_clipped_at_edge() -> None:
    # box runs past right edge (90..110) -> clipped to 90..100
    assert (
        to_yolo_line(90, 0, 20, 10, 1, 100, 50)
        == "0 0.950000 0.100000 0.100000 0.200000"
    )


@pytest.mark.parametrize("category", [0, 11])
def test_ignored_categories_dropped(category: int) -> None:
    assert to_yolo_line(10, 10, 20, 10, category, 100, 50) is None


def test_box_fully_outside_dropped() -> None:
    assert to_yolo_line(200, 10, 20, 10, 4, 100, 50) is None
