"""Step 4c, INSIDE Nuke: guided-filter mattes of SHOT-114 (4096x2160, two people; the shot with the recorded ~16 s per
frame) on 5 frames with the shapes tracked on 2026-11-18 (a COPY of that project), first with the current matte code,
then with refine_alpha of f057fbb. Same reader, same EXR writer. Numbers only; the EXRs stay in tmp/.
Job: {"root", "project", "old_matte", "src", "frames": [..], "work", "out"}"""
import importlib.util
import json
import os
import sys
import time
import traceback

J = json.load(open(os.environ["ST_ACCEPT_JOB"], encoding="utf-8"))
R = {}
try:
    root = J["root"].replace("\\", "/")
    sys.path.insert(0, root + "/src")
    from st_roto import runtime_choice as rc
    b, w = rc.choose("", rc.nvidia_driver_present(), os.path.isdir(root + "/" + rc.DML_DIR))
    os.environ[rc.ACTIVE_ENV], os.environ[rc.REASON_ENV] = b, w
    sys.path += [p.replace("\\", "/") for p in rc.site_dirs(root, b)]
    import nuke
    import numpy as np
    import st_roto_nuke.node as n
    from st_roto import exr, matte
    from st_roto.store import ProjectStore
    from st_roto_nuke import mattes, pixels
    rd = nuke.nodes.Read(file=J["src"], first=J["frames"][0], last=J["frames"][-1])
    g = n.create(rd, J["project"].replace("\\", "/"))
    write = n._inner(g, "write", "STROTO_pixels")
    ctx = {"write": write, "pixel_path": pixels.temp_pixel_path(g.name()), "width": int(rd.width()),
           "height": int(rd.height()), "group": g}
    R["plate"] = [ctx["width"], ctx["height"]]
    raw = n._renderer(ctx, False)
    read_s = []

    def get_rgb(f):
        t = time.time()
        a = raw(f)
        read_s.append(time.time() - t)
        return a

    store = ProjectStore(J["project"])
    shot = store.conn.execute("SELECT id FROM shots").fetchone()[0]
    R["objects"] = [o["name"] for o in store.objects(shot)]
    spec = importlib.util.spec_from_file_location("old_matte", J["old_matte"])
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    get_rgb(J["frames"][0])                                   # warm the file cache: both runs read the same way
    for tag, fn in (("new", matte.refine_alpha), ("old", old.refine_alpha)):
        filt = []

        def timed(*a, _fn=fn, **k):
            t = time.time()
            r = _fn(*a, **k)
            filt.append(time.time() - t)
            return r

        matte.refine_alpha = timed
        del read_s[:]
        per = []
        for f in J["frames"]:                                 # one call per frame: time of a whole frame, EXR written
            t = time.time()
            mattes.render_mattes(get_rgb, store, shot, [f], J["work"] + "/" + tag, method="guided", out_size=(1920, 1080),
                                 colour_transform=n._colour(g))
            per.append(round(time.time() - t, 2))
        R[tag] = {"seconds_per_frame": per, "mean": round(sum(per) / len(per), 2),
                  "plate_read_mean": round(sum(read_s) / len(read_s), 2),
                  "refine_alpha_per_frame": round(sum(filt) / len(per), 2)}
    diff = {}
    for f in J["frames"]:
        a, b = [exr.read_channels([os.path.join(J["work"], t, x) for x in os.listdir(os.path.join(J["work"], t))
                                   if ".%04d." % f in x][0]) for t in ("new", "old")]
        for c in a:
            d = np.abs(a[c].astype(np.float64) - b[c])
            diff[c] = max(diff.get(c, 0.0), float(d.max()))
    R["max_alpha_difference"] = diff
    store.close()
except Exception:
    R["exception"] = traceback.format_exc()
json.dump(R, open(J["out"], "w"), indent=1)
