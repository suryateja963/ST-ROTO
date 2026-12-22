"""Click prompts directly in the viewer, in Python (no C++ overlay).

Nuke's own colour sampler does the picking: Ctrl+click (or Ctrl+Shift+drag for a region) writes the Viewer node's
`colour_sample_bbox` knob and fires knobChanged. While an ST_Roto node is armed ("Click include" / "Click exclude"), the
sample becomes a prompt of that node: a click adds a point, a region sets the box. Measured in Nuke 17.1
(research/probes/2026-12-23_python_route): one click fires the callback about four times, so a sample is taken once,
after the mouse button is released and the knob has been quiet for SETTLE_MS.

nuke.thisNode() / thisKnob() inside the callback cost nothing of the Non-commercial 10-node budget. Arming lasts for
the Nuke session only; nothing is stored in the script.
"""
from __future__ import annotations

import nuke

from st_roto import viewer_pick

KNOB = "colour_sample_bbox"
SETTLE_MS = 150
_STATE = {"group": None, "label": 1, "pending": None, "last": None, "timer": None, "registered": False}


def register():
    """Listen to every Viewer (once per session)."""
    if not _STATE["registered"]:
        nuke.addKnobChanged(_on_viewer_knob, nodeClass="Viewer")
        _STATE["registered"] = True


def arm(group, label: int):
    from . import node as n
    if n._refuse_ai(group):
        return
    register()
    _STATE.update(group=group, label=int(label), pending=None, last=None)
    n._status(group, "clicking: Ctrl+click in the viewer to %s, Ctrl+Shift+drag for a box; 'Stop clicking' ends it"
              % ("include" if label else "exclude"))


def disarm(group=None):
    _STATE.update(group=None, pending=None, last=None)
    if group is not None:
        from . import node as n
        n._status(group, "viewer clicks are off")


def _on_viewer_knob():
    try:
        if _STATE["group"] is None or nuke.thisKnob().name() != KNOB:
            return
        v = nuke.thisNode()
        _STATE["pending"] = ([float(x) for x in nuke.thisKnob().value()], int(v.width()), int(v.height()),
                             int(nuke.frame()))
        _wait()
    except Exception as e:                                    # noqa: BLE001 - never disturb the viewer
        nuke.tprint("ST-ROTO: viewer click ignored: %s" % e)


def _wait():
    try:
        from PySide6 import QtCore
    except ImportError:                                       # Nuke 13-15 ship PySide2
        from PySide2 import QtCore
    if _STATE["timer"] is None:
        t = QtCore.QTimer()
        t.setSingleShot(True)
        t.timeout.connect(_settled)
        _STATE["timer"] = t
    _STATE["timer"].start(SETTLE_MS)                          # restarts while the knob keeps changing


def _settled():
    try:
        try:
            from PySide6 import QtCore, QtWidgets
        except ImportError:
            from PySide2 import QtCore, QtWidgets
        if QtWidgets.QApplication.mouseButtons() != QtCore.Qt.NoButton:
            _wait()                                           # still dragging
            return
        commit()
    except Exception as e:                                    # noqa: BLE001
        nuke.tprint("ST-ROTO: viewer click ignored: %s" % e)


def commit():
    """Turn the pending sample into a prompt of the armed node. Returns the pick, or None."""
    pending, _STATE["pending"] = _STATE["pending"], None
    group = _STATE["group"]
    if pending is None or group is None or pending == _STATE["last"]:
        return None
    try:
        return _apply(group, pending)
    except ValueError as e:                                   # also raised by Nuke when the node was deleted
        try:
            from . import node as n
            n._status(group, "error: %s" % e)
        except ValueError:
            disarm()
        return None


def _apply(group, pending):
    from . import node as n
    bbox, vw, vh, frame = pending
    w, h = int(group.width()), int(group.height())
    if vw > 0 and vh > 0 and abs(vw * h - vh * w) > 0.01 * vh * w:      # the knob is relative: only the shape matters
        raise ValueError("the viewer shows a %dx%d image but this node works on %dx%d: view the plate or this node, "
                         "then click again" % (vw, vh, w, h))
    if frame != int(nuke.frame()):
        raise ValueError("the frame changed after the click; click again")
    p = viewer_pick.classify(bbox, w, h, float(group.pixelAspect()))
    _STATE["last"] = pending
    if p["kind"] == "box":
        group["stroto_box"].setValue([p["x0"], h - p["y1"], p["x1"], h - p["y0"]])
        before = group["stroto_points"].value()
        n.on_set_box(group)
    else:
        group["stroto_click"].setValue([p["x"], h - p["y"]])
        before = group["stroto_points"].value()
        n.on_add_point(group, _STATE["label"])
    if group["stroto_points"].value() != before:              # otherwise the handler wrote its own error
        what = "box set" if p["kind"] == "box" else "%s point at %.0f, %.0f" % (
            "include" if _STATE["label"] else "exclude", p["x"], h - p["y"])
        n._status(group, "%s; Ctrl+click for more, then Preview or Track" % what)
    return p
