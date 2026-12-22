"""Viewer picks: Nuke's own colour sampler as a click / box prompt. Pure Python.

Ctrl+click in Nuke's viewer fills the Viewer node's `colour_sample_bbox` knob, Ctrl+Shift+drag fills it with a region.
The knob is relative to the image centre in units of HALF THE IMAGE WIDTH on both axes (y up), so the vertical value
is scaled by the width times the pixel aspect (measured in Nuke 17.1, research/probes/2026-12-23_python_route). Turning it into pixels needs no C++ viewer overlay.
"""
from __future__ import annotations

UNTOUCHED = (-0.5, -0.3, 0.5, 0.3)      # what the knob holds in Nuke 17.1 before anything was sampled (measured)
REGION_MIN = 3.0        # pixels: a sampled region at least this wide AND high is a box, anything smaller a click


def is_untouched(bbox) -> bool:
    """True if the knob holds Nuke's start value (or zeros): nothing is sampled."""
    return not any(bbox) or all(abs(float(a) - b) < 1e-6 for a, b in zip(bbox, UNTOUCHED))


def to_pixels(bbox, width: int, height: int, pixel_aspect: float = 1.0):
    """colour_sample_bbox -> (x0, y0, x1, y1) in Nuke pixels (y up), corners ordered."""
    if len(bbox) != 4 or width <= 0 or height <= 0 or pixel_aspect <= 0:
        raise ValueError("invalid viewer sample")
    half_w = width / 2.0
    xs = sorted(half_w + float(v) * half_w for v in (bbox[0], bbox[2]))
    ys = sorted(height / 2.0 + float(v) * half_w * pixel_aspect for v in (bbox[1], bbox[3]))
    return xs[0], ys[0], xs[1], ys[1]


def classify(bbox, width: int, height: int, pixel_aspect: float = 1.0) -> dict:
    """-> {"kind": "point", "x", "y"} or {"kind": "box", "x0", "y0", "x1", "y1"} in canonical coordinates (y down).
    Raises ValueError if nothing was sampled or the sample lies outside the image."""
    if is_untouched(bbox):
        raise ValueError("nothing is sampled in the viewer: Ctrl+click the object first")
    x0, y0, x1, y1 = to_pixels(bbox, width, height, pixel_aspect)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    if not (0 <= cx <= width and 0 <= cy <= height):
        raise ValueError("the sampled position (%.0f, %.0f) is outside the image" % (cx, cy))
    if x1 - x0 >= REGION_MIN and y1 - y0 >= REGION_MIN:
        return {"kind": "box", "x0": max(0.0, x0), "y0": max(0.0, height - y1), "x1": min(float(width), x1),
                "y1": min(float(height), height - y0)}
    return {"kind": "point", "x": cx, "y": height - cy}
