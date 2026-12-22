"""DEF-012: evaluate st_roto.quality.part_losses on recorded results (no GPU, no footage, no Nuke needed).
  python research/probes/2026-12-22_part_loss/evaluate.py
Reads the committed numbers of T-068 / T-082 (SA-V: 51 sequences, 4 prompt types, true IoU per frame) and T-126 (the
owner's 7 green-screen shots). Writes result.json next to this file."""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "..", "..", "src"))
from st_roto import quality                                  # noqa: E402
from st_roto.calibration import label_bad                    # noqa: E402


def by_seq(records):
    out = {}
    for r in records:
        out.setdefault(r["seq"], {})[r["frame"]] = r
    return out


def score(rows):
    n = len(rows)
    return {"frames": n, "wrong_below_0.9": round(sum(label_bad(r, 0.9) for r in rows) / max(1, n), 3),
            "wrong_below_0.5": round(sum(label_bad(r, 0.5) for r in rows) / max(1, n), 3)}


def sav(run, drop=None, step=None):
    old = quality.PART_DROP, quality.PART_STEP
    quality.PART_DROP, quality.PART_STEP = drop or old[0], step or old[1]
    try:
        recs = json.load(open(os.path.join(PROBES, "2026-11-16_calibration", run, "calibration.json")))["records"]
        before, part, new, objs_before, objs_after, flagged, flagged_before = [], [], [], 0, 0, set(), set()
        for name, fr in by_seq(recs).items():
            reps = list(fr.values())
            keyed = [f for f, r in fr.items() if r["object_score"] > 0]
            areas = {f: r["area_pred"] for f, r in fr.items()}
            base = quality.review_frames(reps, keyed)
            jumps = quality.area_jumps(areas)
            lost0 = {f for f, lvl, _ in base if lvl == quality.LOST}
            any0 = {f for f, _, _ in base} | set(jumps)
            p = set(quality.part_losses(areas))
            before += [fr[f] for f in lost0]
            part += [fr[f] for f in p]
            new += [fr[f] for f in p - any0]
            objs_before += bool(lost0)
            objs_after += bool(lost0 | p)
            flagged_before |= {(name, f) for f in any0}
            flagged |= {(name, f) for f in any0 | p}
        bad = {(r["seq"], r["frame"]) for r in recs if label_bad(r, 0.9)}
        return {"frames": len(recs), "base_rate": score(recs), "lost_before": score(before), "part_loss": score(part),
                "not_flagged_before": score(new), "objects_with_lost": [objs_before, objs_after],
                "flagged_frames": [len(flagged_before), len(flagged)],
                "wrong_frames_flagged": [round(len(flagged_before & bad) / len(bad), 3), round(len(flagged & bad) / len(bad), 3)]}
    finally:
        quality.PART_DROP, quality.PART_STEP = old


def shots(drop=None, step=None):
    old = quality.PART_DROP, quality.PART_STEP
    quality.PART_DROP, quality.PART_STEP = drop or old[0], step or old[1]
    try:
        out = {}
        for p in sorted(glob.glob(os.path.join(PROBES, "2026-11-18_real_greenscreen", "result_SHOT-*.json"))):
            d = json.load(open(p))
            for model, t in sorted(d["tracking"].items()):
                names = {n for r in t["per_frame"] for n, v in r["objects"].items() if isinstance(v, dict)}
                for n in sorted(names):
                    a = {r["frame"]: r["objects"][n]["area_px"] for r in t["per_frame"] if r["objects"].get(n)}
                    out["%s %s %s" % (d["shot"], model, n)] = sorted(quality.part_losses(a))
        return out
    finally:
        quality.PART_DROP, quality.PART_STEP = old


if __name__ == "__main__":
    res = {"parameters": {k: getattr(quality, k) for k in ("PART_DROP", "PART_STEP", "PART_WINDOW", "PART_MIN_NEIGHBOURS")},
           "sav": {r: sav(r) for r in ("sav", "sav_points3", "sav_box", "sav_box_only")}, "green_screen": shots(),
           "sweep": [dict(drop=d, step=s, sav_box=sav("sav_box", d, s)["part_loss"],
                          green_screen={k: v for k, v in shots(d, s).items() if v})
                     for d in (0.15, 0.2, 0.25) for s in (0.15, 0.2, 0.25, 0.3)]}
    json.dump(res, open(os.path.join(HERE, "result.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "green_screen"}, indent=None))
    print({k: v for k, v in res["green_screen"].items() if v}, "of", len(res["green_screen"]), "object runs")
