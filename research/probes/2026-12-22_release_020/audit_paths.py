"""Steps 4a and 4d: projects in folders named 'SC010 #2' and 'take%25A' reopen with their content in a new Nuke process;
a project reached through a UNC path to this machine opens with the network-drive warning.
  .venv\\Scripts\\python.exe -I audit_paths.py"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, WORK, nuke_job  # noqa: E402

R = {}
for tag, folder in (("hash", "SC010 #2"), ("percent", "take%25A")):
    d = os.path.join(WORK, "paths", folder)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    p = os.path.join(d, "proj.stroto")
    c = nuke_job("4a_%s_create" % tag, root=ROOT, create=p)
    o = nuke_job("4a_%s_open" % tag, root=ROOT, open=p, node=True)
    R[folder] = {"created": c.get("key_as_written"), "content_ok": o.get("content_ok"),
                 "new_process": c.get("pid") != o.get("pid"), "opened": o.get("opened"), "status": o.get("node_status"),
                 "recovery": (o.get("open_report") or {}).get("recovery"), "files_after_close": o.get("files_after_close"),
                 "exceptions": [c.get("exception"), o.get("exception")],
                 "passed": bool(c.get("key_as_written") and o.get("content_ok"))}

local = os.path.join(WORK, "unc")
shutil.rmtree(local, ignore_errors=True)
os.makedirs(local)
unc = "\\\\localhost\\" + local[0] + "$" + local[2:]
try:
    os.listdir(unc)
    reach = True
except OSError as e:
    reach = "%s (winerror %s)" % (type(e).__name__, getattr(e, "winerror", None))
R["unc"] = {"path": unc, "reachable": reach}
if reach is True:
    p = unc + "\\p.stroto"
    c = nuke_job("4d_create", root=ROOT, create=p)
    o = nuke_job("4d_open", root=ROOT, open=p, node=True)
    R["unc"].update({"content_ok": o.get("content_ok"), "status": o.get("node_status"), "opened": o.get("opened"),
                     "exceptions": [c.get("exception"), o.get("exception")],
                     "passed": bool(o.get("content_ok") and "network drive" in (o.get("node_status") or ""))})
json.dump(R, open(os.path.join(WORK, "out", "result_paths.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
