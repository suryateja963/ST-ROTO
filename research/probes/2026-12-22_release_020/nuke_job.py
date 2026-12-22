"""Runs INSIDE Nuke (headless). The job is a JSON file named by the environment variable ST_ACCEPT_JOB (not an argument:
folder names with '#', '%' and spaces must reach the code unchanged).
  {"root": repository to test, or null = whatever the .nuke/init.py of HOME loads (an installed copy),
   "create": project path, "open": project path, "node": true = also open it through an ST_Roto node,
   "track": folder of the synthetic frames, "work": folder for the tracked project, "out": result json}"""
import json
import os
import sys
import traceback

J = json.load(open(os.environ["ST_ACCEPT_JOB"], encoding="utf-8"))
R = {"job": {k: J[k] for k in J if k in ("create", "open")}, "pid": os.getpid()}
PTS = [[100, 100, -20, 0, 20, 0], [300, 100, -20, 0, 20, 0], [300, 300, 20, 0, -20, 0], [100, 300, 20, 0, -20, 0]]


def content(path, store):
    shots = [dict(r) for r in store.conn.execute("SELECT id, name FROM shots")]
    objs = []
    for s in shots:
        for o in store.objects(s["id"]):
            for p in store.shapes(o["id"]):
                objs.append({"object": o["name"], "keys": [[k["frame"], [[float(v) for v in q] for q in k["points"]]]
                                                           for k in store.keys(p["id"])]})
    d = os.path.dirname(path)
    return {"shots": len(shots), "objects": objs,
            "damaged_files": [f for f in os.listdir(d) if ".damaged" in f], "files": sorted(os.listdir(d))}


try:
    if J.get("root"):
        root = J["root"].replace("\\", "/")
        sys.path.insert(0, root + "/src")
        from st_roto import runtime_choice as rc
        b, w = rc.choose(os.environ.get(rc.ENV, ""), rc.nvidia_driver_present(), os.path.isdir(root + "/" + rc.DML_DIR))
        os.environ[rc.ACTIVE_ENV], os.environ[rc.REASON_ENV] = b, w
        sys.path += [p.replace("\\", "/") for p in rc.site_dirs(root, b)]
    import nuke
    import st_roto_nuke.node as n
    from st_roto_nuke import session
    R["code_from"] = os.path.dirname(os.path.abspath(n.__file__))
    R["version"] = n._st_roto_version()
    R["repo_on_path"] = any(os.path.abspath(p).lower().startswith("d:\\st-roto\\src") for p in sys.path)
    if J.get("create"):
        p = J["create"]
        store, bus = session.project(p)
        bus.execute({"op": "create_shot", "row": {"id": "S", "name": "Read1", "width": 1280, "height": 720,
                                                  "source_path": None}})
        bus.execute({"op": "create_object", "row": {"id": "O", "shot_id": "S", "name": "hero"}})
        bus.execute({"op": "create_shape", "row": {"id": "P", "object_id": "O", "name": "hero_shape",
                                                   "point_count": len(PTS)}})
        bus.execute({"op": "set_key", "shape_id": "P", "frame": 7, "points": PTS})
        R["created"] = content(p, store)
        R["key_as_written"] = R["created"]["objects"][0]["keys"] == [[7, [[float(v) for v in q] for q in PTS]]]
        session.close(p)
    if J.get("open"):
        p = J["open"]
        if J.get("node"):
            g = n.create(None, p)
            store, bus = n._open_project(g, p)
            R["node_status"] = g["stroto_status"].value()
        else:
            store, bus = session.project(p)
        R["opened"] = content(p, store)
        R["open_report"] = {k: v for k, v in (session.open_report(p) or {}).items()}
        R["report_text"] = session.report_text(p)
        R["content_ok"] = R["opened"]["objects"] == [
            {"object": "hero", "keys": [[7, [[float(v) for v in q] for q in PTS]]]}] and not R["opened"]["damaged_files"]
        session.close(p)
        R["files_after_close"] = sorted(os.listdir(os.path.dirname(p)))
    if J.get("track"):
        vid = J["track"].replace("\\", "/")
        meta = json.load(open(vid + "/meta.json"))
        nuke.root()["format"].setValue("HD_720")
        rd = nuke.nodes.Read(file=vid + "/frame_####.png", first=0, last=4)
        g = n.create(rd, J["work"].replace("\\", "/") + "/tracked.stroto")
        g["stroto_model"].setValue(J.get("model", "sam2.1-hiera-tiny"))
        g["stroto_object"].setValue("target"); nuke.frame(0)
        g["stroto_click"].setValue([meta["click_xy"][0], meta["h"] - meta["click_xy"][1]]); n.on_add_point(g, 1)
        job = n.on_track(g, background=False)
        R["track_status"] = g["stroto_status"].value()
        from st_roto_ai import registry, runtime
        R["model_dir"] = registry.model_dir(J.get("model", "sam2.1-hiera-tiny"))
        R["sessions_from"] = sorted({os.path.dirname(k[0]) for k in runtime._CACHE})
        R["track_ok"] = bool(job is not None and job.status == "done" and "device cuda" in R["track_status"])
except Exception:
    R["exception"] = traceback.format_exc()
with open(J["out"], "w", encoding="utf-8") as fh:
    json.dump(R, fh, indent=1, default=str)
