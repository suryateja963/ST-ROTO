"""Shared helpers: start Nuke headless with a job for nuke_job.py. Only HOME and the signing-key folder are redirected
(temporary folders); no user setting is touched."""
import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if not os.path.exists(os.path.join(ROOT, "VERSION")):        # copy in research/probes/<date>/
    ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
WORK = os.path.join(ROOT, "tmp", "accept_020")
NUKE = r"C:\Program Files\Nuke17.1v3\Nuke17.1.exe"
FRAMES = os.path.join(ROOT, "research", "probes", "2026-11-15_video", "frames")


def nuke_env(home):
    env = dict(os.environ, HOME=home, ST_ROTO_KEY_DIR=os.path.join(WORK, "keys"))
    env.pop("ST_ROTO_RUNTIME", None)
    return env


def nuke_job(tag, home=None, timeout=900, script="nuke_job.py", **job):
    out = os.path.join(WORK, "out")
    home = home or os.path.join(WORK, "home_plain")
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(home, ".nuke"), exist_ok=True)
    job["out"] = os.path.join(out, tag + ".json")
    if os.path.exists(job["out"]):
        os.remove(job["out"])
    jp = os.path.join(out, tag + ".job.json")
    with open(jp, "w", encoding="utf-8") as fh:
        json.dump(job, fh)
    t = time.time()
    with open(os.path.join(out, tag + ".log"), "w") as log:
        rc = subprocess.call([NUKE, "--nc", "-t", os.path.join(HERE, script)], env=dict(nuke_env(home), ST_ACCEPT_JOB=jp),
                             stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    r = json.load(open(job["out"], encoding="utf-8")) if os.path.exists(job["out"]) else {"exception": "no result"}
    r["exit_code"], r["process_seconds"] = rc, round(time.time() - t, 1)
    return r
