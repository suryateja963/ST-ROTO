"""Click prompts directly in the viewer, in Python (no C++ overlay).

Nuke's own colour sampler does the picking: Ctrl+click (or Ctrl+Shift+drag for a region) writes the Viewer node's
`colour_sample_bbox` knob and fires knobChanged. While an ST_Roto node is armed ("Click include" / "Click exclude"), the
sample becomes a prompt of that node: a click adds a point, a region sets the box. Measured in Nuke 17.1
(research/probes/2026-12-23_python_route): one click fires the callback about four times, so a sample is taken once,
after the mouse button is released and the knob has been quiet for SETTLE_MS. The knob is then put back to its
untouched value: otherwise a click on the centre of the last sampled box only moves that box, and a click on the pixel
that is already sampled changes nothing and fires no callback (both measured).

nuke.thisNode() / thisKnob() inside the callback cost nothing of the Non-commercial 10-node budget. Arming lasts for
the Nuke session only; nothing is stored in the script.
"""
from __future__ import annotations

import nuke

from st_roto import viewer_pick

KNOB = "colour_sample_bbox"
SETTLE_MS = 150
_STATE = {"group": None, "label": 1, "pending": None, "timer": None, "registered": False,
          "sampled": set()}              # names of the viewers that hold a sample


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
    _STATE.update(group=group, label=int(label), pending=None)
    _forget_samples()
    n._status(group, "clicking: Ctrl+click in the viewer to %s, Ctrl+Shift+drag for a box; 'Stop clicking' ends it"
              % ("include" if label else "exclude"))


def disarm(group=None):
    _STATE.update(group=None, pending=None)
    if group is not None:
        from . import node as n
        n._status(group, "viewer clicks are off")


def _on_viewer_knob():
    try:
        if nuke.thisKnob().name() != KNOB:
            return
        bbox, name = [float(x) for x in nuke.thisKnob().value()], nuke.thisNode().fullName()
        if viewer_pick.is_untouched(bbox):                    # our own reset
            return
        _STATE["sampled"].add(name)                           # also while nothing is armed: arm() clears it
        if _STATE["group"] is None:
            return
        _STATE["pending"] = (bbox,) + _viewed_size(name) + (int(nuke.frame()),)
        _wait()
    except Exception as e:                                    # noqa: BLE001 - never disturb the viewer
        nuke.tprint("ST-ROTO: viewer click ignored: %s" % e)


def _viewed_size(viewer: str):
    """Size of the image the viewer shows, (0, 0) if unknown. The Viewer node itself always reports 640x480; an
    expression on its active input gives the real size and costs nothing of the 10-node budget (both measured)."""
    win = nuke.activeViewer()
    i = win.activeInput() if win is not None else None
    try:
        return tuple(int(nuke.expression("%s.input%d.%s" % (viewer, i or 0, k))) for k in ("width", "height"))
    except (RuntimeError, TypeError, ValueError):
        return 0, 0


def _forget_samples():
    """Put the sampler of every sampled viewer back to its untouched value (Tcl: free of the 10-node budget)."""
    names, _STATE["sampled"] = _STATE["sampled"], set()
    for name in names:
        try:
            nuke.tcl("knob root.%s.%s {%s}" % (name, KNOB, " ".join("%g" % v for v in viewer_pick.UNTOUCHED)))
        except RuntimeError:                                  # that viewer was deleted
            pass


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
    if pending is None or group is None:
        return None
    _forget_samples()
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
