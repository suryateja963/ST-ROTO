"""Why test_review_flags_reverse fails: are frames 23 and 24, newly 'lost' by quality.part_losses, really wrong?
Compares the test's shapes with the synthetic shot's exact masks.   python -I flags_vs_truth.py <rev.stroto>"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FRAMES, ROOT, WORK  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.append(os.path.join(ROOT, ".tools", "nuke-py311"))
import cv2  # noqa: E402
from st_roto import matte, quality, views  # noqa: E402
from st_roto.store import ProjectStore  # noqa: E402

s = ProjectStore(sys.argv[1])
o = s.objects("shot1")[0]
lost = {}
for f, l, why in views.review_for_object(s, o["id"]):
    lost.setdefault(f, []).append("%s: %s" % (l, why))
rows = []
for f in range(8, 32):
    gt = cv2.imread(os.path.join(FRAMES, "gt_%04d.png" % f), cv2.IMREAD_GRAYSCALE) > 127
    m, how = matte.object_mask(s, o["id"], f, *gt.shape)
    u = (m | gt).sum()
    rows.append({"frame": f, "key": sorted(how.values()), "iou": round(float((m & gt).sum() / u), 4) if u else None,
                 "true_area": int(gt.sum()), "shape_area": int(m.sum()), "flags": lost.get(f, [])})
s.close()
json.dump(rows, open(os.path.join(WORK, "out", "result_flags_vs_truth.json"), "w"), indent=1)
for r in rows:
    print(r["frame"], r["key"], r["iou"], r["true_area"], r["shape_area"], r["flags"])
