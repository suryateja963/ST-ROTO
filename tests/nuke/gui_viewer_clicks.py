"""GUI integration test of clicking prompts in the viewer (st_roto_nuke.viewer_clicks) on the REAL path: arm -> Ctrl+click
in the Viewer -> knobChanged of `colour_sample_bbox` -> settle timer -> prompt of the ST_Roto node.
Run (GUI): Nuke17.1.exe --nc tests/nuke/gui_viewer_clicks.py   -> tests/nuke/out/gui_viewer_clicks.json, then exits.
Other plates: ST_ROTO_CLICK_PLATE="2048x858" or "640x540x2" (width x height x pixel aspect) -> gui_viewer_clicks_<plate>.json.
Proxy mode (scale 0.5): ST_ROTO_CLICK_PROXY=1 -> gui_viewer_clicks[_<plate>]_proxy.json.

Clicks are Qt events sent to Nuke's viewer widget only (the real mouse is never moved). Truth is independent of the
sampler: the plate's colour encodes its own x (red) and y (green), and is read from Nuke's own window (PrintWindow, so it
works while other windows cover Nuke; Windows only) at the clicked position BEFORE the click.
"""
import ctypes, json, os, sys, tempfile, traceback

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")).replace("\\", "/")
sys.path[:0] = [ROOT + "/src"]
sys.path.append(ROOT + "/.tools/nuke-py311")
import nuke                                           # noqa: E402
try:
    from PySide6 import QtCore, QtGui, QtWidgets
except ImportError:
    from PySide2 import QtCore, QtGui, QtWidgets

Qt, QE, QPoint, QPointF = QtCore.Qt, QtCore.QEvent, QtCore.QPoint, QtCore.QPointF
CTRL, SHIFT = Qt.ControlModifier, Qt.ShiftModifier
OUT = ROOT + "/tests/nuke/out"
PLATE = os.environ.get("ST_ROTO_CLICK_PLATE", "")
W, H, PA = ([float(v) for v in PLATE.split("x")] + [1.0])[:3] if PLATE else (1280.0, 720.0, 1.0)
W, H = int(W), int(H)
PROXY = os.environ.get("ST_ROTO_CLICK_PROXY") == "1"
TOLERANCE = 2.0                                       # image pixels (one viewer pixel is < 1 image pixel when zoomed in)
R = {"nuke": nuke.NUKE_VERSION_STRING, "gui": bool(nuke.GUI), "plate": [W, H, PA], "proxy": PROXY, "checks": {}, "messages": []}
S = {}
# red / green = x / y modulo 32, blue = the 32-pixel cell modulo 8: one displayed pixel gives x and y modulo 256
EXPR = dict(expr0="(x%32+0.5)/32", expr1="(y%32+0.5)/32", expr2="((floor(x/32)%8)*8+floor(y/32)%8+0.5)/64", expr3="1")


def finish():
    R["passed"] = bool(R["checks"]) and S.get("complete", False) and all(R["checks"].values()) and not R["messages"]
    os.makedirs(OUT, exist_ok=True)
    name = "gui_viewer_clicks%s%s.json" % ("_" + PLATE if PLATE else "", "_proxy" if PROXY else "")
    json.dump(R, open(OUT + "/" + name, "w"), indent=1, default=str)
    os._exit(0)


def drive(gen):
    """Run a generator as timer steps: `yield ms` returns to Nuke's event loop (the viewer redraws only then)."""
    def step():
        try:
            ms = next(gen)
        except StopIteration:
            return finish()
        except Exception:                             # noqa: BLE001 - executed by a Qt timer: record it
            R["error"] = traceback.format_exc()
            return finish()
        QtCore.QTimer.singleShot(int(ms), step)
    step()


# ---------------------------------------------------------------------------------------------- viewer simulation
def widget(cls):
    ws = [w for w in QtWidgets.QApplication.allWidgets() if w.isVisible() and w.metaObject().className() == cls]
    return max(ws, key=lambda w: w.width() * w.height())


def mouse(kind, p, button, buttons, mods):
    """Viewer_Window handles the event, but reads positions relative to Image_Window (measured)."""
    ev = QtGui.QMouseEvent(kind, QPointF(p), QPointF(S["im"].mapToGlobal(p)), button, buttons, mods)
    QtWidgets.QApplication.sendEvent(S["w"], ev)


def drag(a, b, mods, button=Qt.LeftButton, settle=40):
    mouse(QE.MouseMove, a, Qt.NoButton, Qt.NoButton, mods); yield 20
    mouse(QE.MouseButtonPress, a, button, button, mods); yield 20
    for i in ((1, 2, 3, 4) if a != b else (4,)):
        mouse(QE.MouseMove, a + (b - a) * (i / 4.0), Qt.NoButton, button, mods); yield 15
    mouse(QE.MouseButtonRelease, b, button, Qt.NoButton, mods); yield settle


def at(fx, fy):
    return QPoint(int(S["im"].width() * fx), int(S["im"].height() * fy))


def sampled():
    """Image position of the last sample; only used to steer the view, never as truth."""
    b = S["viewer"]["colour_sample_bbox"].value()
    return W / 2 + (b[0] + b[2]) * W / 4, H / 2 + (b[1] + b[3]) * W * PA / 4


def centre_view(tx, ty):
    """Zoom in below 0.8 image px per widget px and pan until (tx, ty) is in the middle (nothing may be armed)."""
    c, d = at(.5, .5), at(.56, .44)
    for _ in range(16):
        S["viewer"]["colour_sample_bbox"].setValue([-0.5, -0.3, 0.5, 0.3])
        yield from drag(c, c, CTRL); p = sampled()
        yield from drag(d, d, CTRL); q = sampled()
        sx, sy = (q[0] - p[0]) / (d.x() - c.x()), (q[1] - p[1]) / (c.y() - d.y())
        mx, my = (p[0] - tx) / sx, (ty - p[1]) / sy
        if abs(mx) > 8 or abs(my) > 8:
            lx, ly = S["im"].width() * .45, S["im"].height() * .45
            e = c + QPoint(int(max(-lx, min(lx, mx))), int(max(-ly, min(ly, my))))
            yield from drag(c, e, Qt.NoModifier, Qt.MiddleButton)
        elif sy > 0.8:
            for _ in range(3):
                ev = QtGui.QWheelEvent(QPointF(c), QPointF(S["im"].mapToGlobal(c)), QPoint(), QPoint(0, 120),
                                       Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
                QtWidgets.QApplication.sendEvent(S["w"], ev); yield 40
        else:
            break
    yield 300


def shown(p):
    """RGB (0..1) that Nuke's window shows at Image_Window position p."""
    top = S["im"].window(); d = top.devicePixelRatioF(); q = S["im"].mapTo(top, p)
    u, g, vp = ctypes.windll.user32, ctypes.windll.gdi32, ctypes.c_void_p
    for f in (u.GetDC, g.CreateCompatibleDC, g.CreateCompatibleBitmap, g.SelectObject):
        f.restype = vp
    hwnd = vp(int(top.winId())); dc = vp(u.GetDC(hwnd)); mem = vp(g.CreateCompatibleDC(dc))
    bmp = vp(g.CreateCompatibleBitmap(dc, int(top.width() * d), int(top.height() * d)))
    g.SelectObject(mem, bmp); u.PrintWindow(hwnd, mem, 3)
    c = g.GetPixel(mem, int((q.x() + .5) * d), int((q.y() + .5) * d))
    g.DeleteObject(bmp); g.DeleteDC(mem); u.ReleaseDC(hwnd, dc)
    return [(c >> s & 255) / 255.0 for s in (0, 8, 16)]


def spot(fx, fy):
    """A position near (fx, fy) that is safely inside one 32-pixel cell of the code, and its true x, y modulo 256.
    The neighbours must be readable too and red must grow to the right, green upwards: a border blends two cells. With
    pixel aspect 2 one image pixel is ~3.8 screen pixels wide, so the sideways neighbours are 5 screen pixels away."""
    base = at(fx, fy)
    for k in range(60):
        p = base + QPoint((k % 12) * 7, (k // 12) * 5)
        c, le, ri, up, dn = [shown(p + QPoint(*d)) for d in ((0, 0), (-5, 0), (5, 0), (0, -3), (0, 3))]
        if (le[0] < c[0] < ri[0] and dn[1] < c[1] < up[1] and .1 < c[0] < .9 and .1 < c[1] < .9
                and ri[0] - le[0] < .3 and up[1] - dn[1] < .3):
            cell = int(c[2] * 64)
            return p, (c[0] * 32 + 32 * (cell // 8), c[1] * 32 + 32 * (cell % 8))
    raise RuntimeError("no readable plate colour near %.2f, %.2f" % (fx, fy))


def off(value, truth):
    return round((value - truth + 128) % 256 - 128, 2)


# ------------------------------------------------------------------------------------------------------- the test
def test():
    import st_roto_nuke.node as stnode
    import st_roto_nuke.viewer_clicks as vc
    tprint = nuke.tprint
    nuke.tprint = lambda *a, **k: (R["messages"].append(" ".join(map(str, a))), tprint(*a, **k))
    nuke.addFormat("%d %d %g st_click" % (W, H, PA))
    root = nuke.root(); root["format"].setValue("st_click"); root["last_frame"].setValue(10)
    root["proxy"].setValue(PROXY)
    nuke.frame(1)
    src = nuke.nodes.Expression(**EXPR)
    g = stnode.create(src, os.path.join(tempfile.mkdtemp(), "clicks.stroto"))
    g.hideControlPanel()                               # its on-screen handles would hide the plate colours we read
    nuke.connectViewer(0, src); yield 2000
    S["viewer"] = nuke.activeViewer().node(); S["w"], S["im"] = widget("Viewer_Window"), widget("Image_Window")
    S["viewer"]["viewerProcess"].setValue("None"); yield 200
    vc.register()
    C, wait = R["checks"], vc.SETTLE_MS + 200

    yield from centre_view(W * .45, H * .55)
    C["not armed: clicks add nothing"] = not g["stroto_points"].value()

    def points():
        return points_of(g["stroto_points"].value())

    def one(name, fx, fy, label):
        """One Ctrl+click: exactly one new point, right label, right place."""
        before = points(); p, truth = spot(fx, fy)
        S["last"] = p
        yield from drag(p, p, CTRL); yield wait
        after = points(); new = after[len(before):]
        err = [off(new[0][0], truth[0]), off(H - new[0][1], truth[1])] if new else None
        R.setdefault("clicks", {})[name] = {"new": new, "error_px": err, "status": g["stroto_status"].value()}
        C[name] = len(new) == 1 and after[:len(before)] == before and new[0][2] == label and max(map(abs, err)) <= TOLERANCE

    R["node_size"] = [g.width(), g.height()]
    vc.arm(g, 1); yield 50
    yield from one("include click 1", .42, .40, 1)
    yield from one("include click 2", .60, .62, 1)
    vc.arm(g, 0); yield 50
    yield from one("exclude click", .30, .66, 0)
    vc.arm(g, 1); yield 50
    (a, ta), (b, tb), n0 = spot(.40, .34), spot(.62, .70), points()
    yield from drag(a, b, CTRL | SHIFT); yield wait
    box = box_of(g["stroto_points"].value())           # canonical: y down
    R["box"] = {"box": box, "status": g["stroto_status"].value(),
                "error_px": [off(box[0], ta[0]), off(H - box[1], ta[1]), off(box[2], tb[0]), off(H - box[3], tb[1])] if box else None}
    C["Ctrl+Shift+drag sets one box"] = bool(box) and points() == n0 and max(map(abs, R["box"]["error_px"])) <= TOLERANCE
    # Nuke's own sample box has a move handle in its centre: the first click there must be a point as well
    n0, p = points(), QPoint((a.x() + b.x()) // 2, (a.y() + b.y()) // 2)
    yield from drag(p, p, CTRL); yield wait
    new, want = points()[len(n0):], ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2) if box else (0, 0)
    R["box_centre_click"] = {"new": new, "box_centre": want, "status": g["stroto_status"].value()}
    C["include click on the box centre"] = len(new) == 1 and max(abs(new[0][0] - want[0]), abs(new[0][1] - want[1])) <= TOLERANCE
    yield from one("include click inside the box", .55, .60, 1)
    n0 = points(); yield from drag(S["last"], S["last"], CTRL); yield wait
    C["clicking the same pixel again is not lost"] = len(points()) == len(n0) + 1
    C["the clicks left the box alone"] = box_of(g["stroto_points"].value()) == box
    vc.disarm(g); before = g["stroto_points"].value(); p, _t = spot(.36, .50)
    yield from drag(p, p, CTRL); yield wait
    C["disarmed: click adds nothing"] = g["stroto_points"].value() == before
    nuke.frame(2); yield 300
    vc.arm(g, 1); p, _t = spot(.36, .50)
    yield from drag(p, p, CTRL); yield wait
    R["second_frame_status"] = g["stroto_status"].value()
    C["second frame: readable error, nothing added"] = (R["second_frame_status"].startswith("error:") and "frame" in
                                                        R["second_frame_status"] and g["stroto_points"].value() == before)
    nuke.delete(g); p, _t = spot(.55, .45)
    yield from drag(p, p, CTRL); yield wait
    C["node deleted while armed: disarmed without an error"] = vc._STATE["group"] is None and not R["messages"]
    S["complete"] = True


def points_of(text):
    """[[x, y, label], ...] of the include / exclude clicks, canonical coordinates (y down)."""
    from st_roto import prompts
    return [[p["x"], p["y"], p["label"]] for p in prompts.load(text) if p["label"] in (prompts.INCLUDE, prompts.EXCLUDE)]


def box_of(text):
    """[x0, y0, x1, y1] (canonical) of the only box, or None."""
    from st_roto import prompts
    c = [(p["x"], p["y"]) for p in prompts.load(text) if p["label"] in (prompts.BOX_TL, prompts.BOX_BR)]
    return [*c[0], *c[1]] if len(c) == 2 else None


QtCore.QTimer.singleShot(2000, lambda: drive(test()))
QtCore.QTimer.singleShot(60000, finish)
