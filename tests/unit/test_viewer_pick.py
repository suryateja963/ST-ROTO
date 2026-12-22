"""Viewer sample -> prompt coordinates (st_roto.viewer_pick)."""
import pytest

from st_roto import viewer_pick as vp


def knob(x0, y0, x1, y1, w, h, pa=1.0):
    """Pixels (y up) -> what the Viewer knob holds."""
    return [(x0 - w / 2) / (w / 2), (y0 - h / 2) / (w * pa / 2), (x1 - w / 2) / (w / 2), (y1 - h / 2) / (w * pa / 2)]


@pytest.mark.parametrize("w,h,pa", [(1280, 720, 1.0), (1000, 1000, 1.0), (2048, 858, 1.0), (960, 1080, 2.0)])
def test_click_round_trip(w, h, pa):
    p = vp.classify(knob(300, 200, 301, 201, w, h, pa), w, h, pa)
    assert p["kind"] == "point"
    assert (p["x"], p["y"]) == pytest.approx((300.5, h - 200.5))


def test_region_is_a_box_in_any_corner_order_and_is_clipped():
    p = vp.classify(knob(400, 500, 100, 200, 1280, 720), 1280, 720)
    assert [p[k] for k in ("x0", "y0", "x1", "y1")] == pytest.approx([100, 220, 400, 520])
    p = vp.classify(knob(-50, 100, 400, 800, 1280, 720), 1280, 720)
    assert p["kind"] == "box" and p["x0"] == 0 and p["y0"] == 0


def test_nothing_sampled_and_outside_are_refused():
    with pytest.raises(ValueError, match="nothing is sampled"):
        vp.classify([0, 0, 0, 0], 1280, 720)
    with pytest.raises(ValueError, match="nothing is sampled"):
        vp.classify([-0.5, -0.3, 0.5, 0.3], 1280, 720)
    with pytest.raises(ValueError, match="outside"):
        vp.classify(knob(1500, 100, 1501, 101, 1280, 720), 1280, 720)
