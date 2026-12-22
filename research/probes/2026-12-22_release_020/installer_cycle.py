"""Step 6: install 0.1.0 -> upgrade 0.2.0 -> reinstall -> roll back -> uninstall with the BUILT exe files, in temporary
--base / --home folders. One stage per call, results are added to out/result_installer.json.
  .venv\\Scripts\\python.exe -I installer_cycle.py init|a|b|c|d|e"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FRAMES, NUKE, ROOT, WORK, nuke_env, nuke_job  # noqa: E402

I = os.path.join(WORK, "install")
BASE, HOME = os.path.join(I, "base"), os.path.join(I, "home")
INIT = os.path.join(HOME, ".nuke", "init.py")
R010, R020 = os.path.join(ROOT, "dist", "release"), os.path.join(ROOT, "dist", "release", "0.2.0")
ONLY = os.path.join(I, "only_main_020")                       # the 0.2.0 exe and main zip, no model packages
PROJ = os.path.join(I, "projects", "from_010.stroto")
OUT = os.path.join(WORK, "out", "result_installer.json")
LARGE = "sam2.1-hiera-large"
TEXT = ("# -*- coding: cp1252 -*-\r\n# Einstellungen f\xfcr das Compositing, caf\xe9\r\nimport nuke\r\n\r\n"
        "nuke.tprint('ARTIST INIT LOADED')\r\n\r\n")
ORIGINAL = TEXT.encode("cp1252")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def rd(p):
    with open(p, "rb") as fh:
        return fh.read()


def wr(p, b):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as fh:
        fh.write(b)


def exe(folder, *args):
    """The built exe; --base and --home are always given."""
    t = time.time()
    p = subprocess.run([os.path.join(folder, "ST-ROTO-Setup.exe"), *args, "--base", BASE, "--home", HOME],
                       capture_output=True, text=True, timeout=1800)
    o = p.stdout
    i = o.find("{")
    try:
        js = json.loads(o[i:]) if i >= 0 else None
    except ValueError:
        js = None
    return {"command": " ".join(args[:1]), "exit": p.returncode, "seconds": round(time.time() - t, 1), "json": js,
            "error_tail": (p.stderr or "")[-600:] if p.returncode else ""}


def verify(version):
    """Every file of an installed version against its INSTALL_MANIFEST.json (size + SHA-256), and the reverse. The exe
    has no verify command; this is the same check as st_roto_setup.verify, done independently."""
    d = os.path.join(BASE, version)
    man = json.load(open(os.path.join(d, "INSTALL_MANIFEST.json"), encoding="utf-8"))["files"]
    bad = []
    for rel, e in man.items():
        p = os.path.join(d, rel)
        if not os.path.exists(p):
            bad.append(rel + " missing"); continue
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for c in iter(lambda: fh.read(1 << 22), b""):
                h.update(c)
        if h.hexdigest() != e["sha256"]:
            bad.append(rel + " changed")
    have = {os.path.relpath(os.path.join(a, f), d).replace("\\", "/") for a, _, fs in os.walk(d) for f in fs
            if "__pycache__" not in a}
    return {"files": len(man), "bad": bad, "large_files_in_manifest": sum(k.startswith("models/onnx/%s/" % LARGE) for k in man),
            "not_in_manifest": sorted(have - set(man) - {"INSTALL_MANIFEST.json"})[:10]}


def large_ok(st):
    return LARGE in ((st["json"] or {}).get("models") or [])


def init_state():
    if not os.path.exists(INIT):
        return {"exists": False}
    b = rd(INIT)
    return {"exists": True, "artist_part_intact": b.startswith(ORIGINAL), "blocks": b.count(b"# >>> ST-ROTO >>>"),
            "sha256": sha(b), "bare_lf": b.replace(b"\r\n", b"").count(b"\n"),
            "backup_copy": os.path.exists(INIT + ".before-st-roto")}


def nuke_init_only(tag):
    """Does Nuke itself start with this init.py? (no ST-ROTO job)"""
    p = subprocess.run([NUKE, "--nc", "-t", "-c", "1G", os.path.join(WORK, "noop.py")], env=nuke_env(HOME),
                       capture_output=True, text=True, timeout=300, errors="replace")
    o = p.stdout + p.stderr
    open(os.path.join(WORK, "out", tag + ".log"), "w", encoding="utf-8").write(o)
    return {"exit": p.returncode, "artist_line_ran": "ARTIST INIT LOADED" in o, "syntax_error": "SyntaxError" in o or "Non-UTF-8" in o}


def stage_init():
    if os.path.isdir(I):
        raise SystemExit("%s exists: look at it first" % I)
    os.makedirs(HOME)
    wr(os.path.join(WORK, "noop.py"), b"print('noop ran')\n")
    r = {}
    wr(INIT, ORIGINAL.split(b"\r\n", 1)[1])                   # same file without the coding line
    r["nuke_with_cp1252_no_coding_line_without_st_roto"] = nuke_init_only("6_init_nocoding")
    wr(INIT, ORIGINAL)
    r["nuke_with_cp1252_and_coding_line_without_st_roto"] = nuke_init_only("6_init_coding")
    return r


def stage_a():
    r = {}
    wr(INIT, ORIGINAL)
    r["install_010_over_cp1252"] = exe(R010, "install", "--source", os.path.join(R010, "ST-ROTO-0.1.0.zip"))
    r["init_after_that"] = init_state()
    r["base_after_that"] = sorted(os.listdir(BASE)) if os.path.isdir(BASE) else []
    if r["install_010_over_cp1252"]["exit"]:
        r["known_bug_seen"] = True
        plain = b"# plain UTF-8 file of the artist\nimport nuke\n"
        wr(INIT, plain)
        r["install_010_over_utf8"] = exe(R010, "install", "--source", os.path.join(R010, "ST-ROTO-0.1.0.zip"))
        b = rd(INIT)
        block = b[b.index(b"# >>> ST-ROTO >>>"):]
        r["status_010"] = exe(R010, "status")
        wr(INIT, ORIGINAL + block)                            # the artist's own file + the block 0.1.0 wrote
        r["switched_to_cp1252_with_010_block"] = init_state()
    else:
        r["status_010"] = exe(R010, "status")
    r["verify"] = verify("0.1.0")
    os.makedirs(os.path.dirname(PROJ), exist_ok=True)
    r["project"] = nuke_job("6a_create", home=HOME, create=PROJ)
    ctl = os.path.join(I, "projects", "SC010 #2", "control.stroto")
    os.makedirs(os.path.dirname(ctl), exist_ok=True)
    nuke_job("6a_control_create", home=HOME, create=ctl)
    c = nuke_job("6a_control_open", home=HOME, open=ctl)
    r["control_010_project_in_hash_folder"] = {k: c.get(k) for k in ("version", "content_ok", "opened", "exception")}
    r["passed"] = bool(large_ok(r["status_010"]) and not r["verify"]["bad"] and r["project"].get("key_as_written")
                       and r["project"].get("version") == "0.1.0" and "0.1.0" in r["project"].get("code_from", ""))
    return r


def stage_a_project():
    """Stage a again without the installs (first run: my script had not made the projects folder)."""
    r = json.load(open(OUT))["a"]
    r["project"] = nuke_job("6a_create", home=HOME, create=PROJ)
    r["passed"] = bool(large_ok(r["status_010"]) and not r["verify"]["bad"] and r["project"].get("key_as_written")
                       and r["project"].get("version") == "0.1.0" and "0.1.0" in r["project"].get("code_from", ""))
    return r


def nuke_checks(tag, version, large=False):
    o = nuke_job(tag + "_open", home=HOME, open=PROJ, node=True)
    work = os.path.join(I, "projects", tag)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    t = nuke_job(tag + "_track", home=HOME, track=FRAMES, work=work)
    r = {"open": {k: o.get(k) for k in ("version", "code_from", "repo_on_path", "content_ok", "node_status", "exception")},
         "track": {k: t.get(k) for k in ("version", "code_from", "repo_on_path", "track_ok", "track_status", "model_dir",
                                         "sessions_from", "exception")}}
    log = open(os.path.join(WORK, "out", tag + "_track.log"), errors="replace").read()
    r["artist_init_line_ran"] = "ARTIST INIT LOADED" in log
    ok = o.get("content_ok") and t.get("track_ok") and r["artist_init_line_ran"]
    for x in (o, t):
        ok = ok and x.get("version") == version and os.path.join(BASE, version).lower() in x.get("code_from", "").lower() \
            and not x.get("repo_on_path")
    if large:
        work = os.path.join(I, "projects", tag + "_large")
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work)
        l = nuke_job(tag + "_track_large", home=HOME, track=FRAMES, work=work, model=LARGE)
        r["track_large"] = {k: l.get(k) for k in ("track_ok", "track_status", "model_dir", "sessions_from", "exception")}
        ok = ok and l.get("track_ok") and os.path.join(BASE, version).lower() in str(l.get("model_dir")).lower()
    r["passed"] = bool(ok)
    return r


def stage_b():
    os.makedirs(ONLY, exist_ok=True)
    for f in ("ST-ROTO-Setup.exe", "ST-ROTO-0.2.0.zip"):
        if not os.path.exists(os.path.join(ONLY, f)):
            os.link(os.path.join(R020, f), os.path.join(ONLY, f))          # hard link: no second copy on the disk
    r = {"folder": sorted(os.listdir(ONLY)), "init_before": init_state()}
    r["upgrade"] = exe(ONLY, "upgrade", "--source", os.path.join(ONLY, "ST-ROTO-0.2.0.zip"))
    r["status"], r["verify"], r["init"] = exe(ONLY, "status"), verify("0.2.0"), init_state()
    r["nuke"] = nuke_checks("6b", "0.2.0", large=True)
    r["passed"] = bool(r["upgrade"]["exit"] == 0 and LARGE in r["upgrade"]["json"]["installed"]["models_carried_over"]
                       and large_ok(r["status"]) and r["status"]["json"]["active"] == "0.2.0" and not r["verify"]["bad"]
                       and r["init"]["artist_part_intact"] and r["init"]["blocks"] == 1 and r["nuke"]["passed"])
    return r


def stage_c():
    r = {"reinstall": exe(ONLY, "install", "--source", os.path.join(ONLY, "ST-ROTO-0.2.0.zip"))}
    r["status"], r["verify"], r["init"] = exe(ONLY, "status"), verify("0.2.0"), init_state()
    r["passed"] = bool(r["reinstall"]["exit"] == 0 and large_ok(r["status"]) and not r["verify"]["bad"]
                       and r["verify"]["large_files_in_manifest"] > 0 and r["init"]["artist_part_intact"]
                       and r["init"]["blocks"] == 1 and r["status"]["json"]["previous"] == "0.1.0")
    return r


def stage_d():
    r = {"rollback": exe(ONLY, "rollback")}
    r["status"], r["init"] = exe(ONLY, "status"), init_state()
    r["nuke"] = nuke_checks("6d", "0.1.0")
    r["passed"] = bool(r["rollback"]["exit"] == 0 and r["status"]["json"]["active"] == "0.1.0" and r["nuke"]["passed"]
                       and r["init"]["artist_part_intact"])
    return r


def stage_e():
    r = {"uninstall": exe(ONLY, "uninstall")}
    b = rd(INIT) if os.path.exists(INIT) else b""
    r["init_byte_for_byte"] = b == ORIGINAL
    r["sha256"] = [sha(ORIGINAL), sha(b)]
    r["left_in_dot_nuke"] = sorted(os.listdir(os.path.dirname(INIT)))
    r["base_left"] = sorted(os.listdir(BASE)) if os.path.isdir(BASE) else None
    r["project_still_there"] = os.path.exists(PROJ)
    r["passed"] = bool(r["uninstall"]["exit"] == 0 and r["init_byte_for_byte"] and r["base_left"] is None)
    return r


def stage_f():
    """Extra: a first install of 0.2.0 straight over the artist's Windows-1252 file (what 0.1.0 could not do)."""
    wr(INIT, ORIGINAL)
    r = {"install": exe(ONLY, "install", "--source", os.path.join(ONLY, "ST-ROTO-0.2.0.zip")), "init": init_state()}
    r["copy_equals_original"] = rd(INIT + ".before-st-roto") == ORIGINAL if r["init"]["backup_copy"] else None
    r["uninstall"] = exe(ONLY, "uninstall")
    r["init_byte_for_byte"] = rd(INIT) == ORIGINAL
    r["left_in_dot_nuke"] = sorted(os.listdir(os.path.dirname(INIT)))
    r["passed"] = bool(r["install"]["exit"] == 0 and r["init"]["artist_part_intact"] and r["copy_equals_original"]
                       and r["uninstall"]["exit"] == 0 and r["init_byte_for_byte"])
    return r


def stage_g():
    """The rebuilt 0.2.0 files: first install over the Windows-1252 init.py, model packages next to the main zip."""
    wr(INIT, ORIGINAL)
    r = {"install": exe(R020, "install", "--source", os.path.join(R020, "ST-ROTO-0.2.0.zip"))}
    r["status"], r["verify"], r["init"] = exe(R020, "status"), verify("0.2.0"), init_state()
    r["uninstall"] = exe(R020, "uninstall")
    r["init_byte_for_byte"] = rd(INIT) == ORIGINAL
    r["base_left"] = sorted(os.listdir(BASE)) if os.path.isdir(BASE) else None
    r["passed"] = bool(r["install"]["exit"] == 0 and large_ok(r["status"]) and r["status"]["json"]["active"] == "0.2.0"
                       and not r["verify"]["bad"] and not r["verify"]["not_in_manifest"]
                       and r["verify"]["large_files_in_manifest"] == 12 and r["init"]["artist_part_intact"]
                       and r["uninstall"]["exit"] == 0 and r["init_byte_for_byte"] and r["base_left"] is None)
    return r


if __name__ == "__main__":
    allr = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for s in sys.argv[1:]:
        allr[s] = globals()["stage_" + s]()
        json.dump(allr, open(OUT, "w"), indent=1)
        print(s, json.dumps(allr[s], indent=1))
