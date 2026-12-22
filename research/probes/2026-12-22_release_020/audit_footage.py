"""Steps 4b and 4c on the owner's footage (read in place, numbers only).
  .venv\\Scripts\\python.exe -I audit_footage.py [118] [mattes]"""
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NUKE, ROOT, WORK, nuke_env, nuke_job  # noqa: E402

PROBE = os.path.join(ROOT, "research", "probes", "2026-11-18_real_greenscreen")
which = sys.argv[1:] or ["118", "mattes"]
out = os.path.join(WORK, "out")
os.makedirs(out, exist_ok=True)

if "118" in which:
    work = os.path.join(WORK, "SHOT-118_tiny")
    home = os.path.join(WORK, "home_plain")
    os.makedirs(os.path.join(home, ".nuke"), exist_ok=True)
    with open(os.path.join(out, "4b_run.log"), "w") as log:
        subprocess.call([NUKE, "--nc", "-t", os.path.join(PROBE, "run_shot.py"), "shot=SHOT-118", "model=sam2.1-hiera-tiny",
                         "work=" + work.replace("\\", "/"), "mattes=1"], env=nuke_env(home), stdout=log,
                        stderr=subprocess.STDOUT, timeout=1800)
    run = json.load(open(os.path.join(work, "run.json")))
    sys.path.insert(0, os.path.join(ROOT, "src"))
    sys.path.append(os.path.join(ROOT, ".tools", "nuke-py311"))
    from st_roto import views
    from st_roto.store import ProjectStore
    s = ProjectStore(os.path.join(work, "SHOT-118.stroto"))
    shot = s.conn.execute("SELECT id FROM shots").fetchone()[0]
    r = {"ok": run.get("ok"), "steps": run["steps"], "exception": run.get("exception"), "objects": {}}
    for o in s.objects(shot):
        rv = views.review_for_object(s, o["id"])
        r["objects"][o["name"]] = {"lost": sorted({f for f, l, _ in rv if l == "lost"}),
                                   "check": sorted({f for f, l, _ in rv if l == "check"}),
                                   "reasons": [[f, l, t] for f, l, t in rv]}
    s.close()
    json.dump(r, open(os.path.join(out, "result_118.json"), "w"), indent=1)
    print(json.dumps(r, indent=1))

if "mattes" in which:
    work = os.path.join(WORK, "mattes_114")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    prj = os.path.join(work, "SHOT-114.stroto")
    shutil.copy2(os.path.join(ROOT, "tmp", "greenscreen", "SHOT-114_tiny", "SHOT-114.stroto"), prj)
    oldm = os.path.join(work, "old_matte.py")
    with open(oldm, "wb") as fh:
        fh.write(subprocess.check_output(["git", "show", "f057fbb:src/st_roto/matte.py"], cwd=ROOT))
    src = [l for l in open(os.path.join(PROBE, "run_shot.py"), encoding="utf-8") if l.startswith("SRC = ")][0].split('"')[1]
    r = nuke_job("result_mattes", script="matte_job.py", root=ROOT, project=prj, old_matte=oldm, work=work,
                 src=src + "/SHOT-114/SHOT-114_#####.tif", frames=[18, 40, 60, 80, 100])
    print(json.dumps(r, indent=1))
