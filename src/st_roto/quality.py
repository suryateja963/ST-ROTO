"""Which AI frames should an artist review? (master prompt §9: confidence estimates, failure detection). Pure Python.

The thresholds are HEURISTICS from the synthetic test shot (research/probes/2026-11-16_corrections: a frame whose
object score was 0.025 flipped between "present" and "absent" on tiny input differences; neighbours scored 0.96
and 1.09). They must be calibrated on real footage by the benchmark programme before being trusted.
"""
from __future__ import annotations

OBJECT_SCORE_MARGIN = 1.0      # |score| below this: the present/absent decision is fragile
IOU_PRED_MIN = 0.7             # the model's own quality estimate of its mask
AREA_JUMP = 0.35               # T-078: relative area change vs BOTH nearest present neighbours (SA-V: kept, see below)
PART_DROP = 0.15               # DEF-012: area this far below the median of the frames around it ...
PART_STEP = 0.20               # ... and the drop starts AND ends with a jump this big between two frames = part lost
PART_WINDOW = 12               # frames looked at on each side (a loss longer than about this is not found)
PART_MIN_NEIGHBOURS = 3
LOST_MAX_GAP = 16              # absent runs up to this many frames (~0.7 s at 24 fps) are LOST (likely AI dropouts);
# longer runs are usually real exits/occlusions: only their first and last frame get CHECK. Measured on SA-V (T-068,
# research/probes/2026-11-16_calibration/RESULTS_sav.md): runs <= 4 samples at 6 fps were ~50 % real dropouts,
# runs >= 9 samples only 12 %; flagging every absent frame put 57 % of all flags on frames where the object was gone.


# PART_* : chosen on the owner's SHOT-118 and the SA-V subset together, no held-out set
# (research/probes/2026-12-22_part_loss/RESULTS.md).

LOST, CHECK = "lost", "check"
# Measured on the synthetic shot (research/probes/2026-11-16_corrections/forward_reports.json): after an occlusion the
# object score fell to 0.15-0.94 on frames whose masks were still IoU 0.993-0.996 vs ground truth, while in reverse the
# same region was really lost. Hence two levels: LOST = object missing between visible frames (fix it);
# CHECK = model uncertain or low predicted quality (glance at it). Predicted IoU correlated only 0.50 with real IoU there.


def area_jumps(areas: dict, threshold: float = None) -> dict:
    """{frame: relative change} for frames whose area differs by more than `threshold` from BOTH nearest frames
    that have an area (> 0). Catches confidently wrong frames the model's own scores miss (T-078: the synthetic
    split frame, score 8.0, predicted IoU 0.98, true IoU 0.42). Uncalibrated: CHECK level only."""
    t = AREA_JUMP if threshold is None else threshold
    fs = sorted(f for f, a in areas.items() if a and a > 0)
    out = {}
    for i, f in enumerate(fs):
        if i == 0 or i == len(fs) - 1:
            continue
        a, p, n = areas[f], areas[fs[i - 1]], areas[fs[i + 1]]
        dp, dn = abs(a - p) / max(a, p), abs(a - n) / max(a, n)
        if dp > t and dn > t:
            out[f] = round(min(dp, dn), 3)
    return out


def part_losses(areas: dict) -> dict:
    """{frame: relative loss} for frames where a PART of the object vanished for a while (DEF-012: the shape lost a
    man's shirt and trousers on six frames in a row, which `area_jumps` cannot see: the frames in the middle of the
    run look like their neighbours, and the drop was 27 %). A run of neighbouring frames is reported when each is
    more than PART_DROP smaller than the median of the frames within PART_WINDOW, and the area jumps by more than
    PART_STEP on the way in and on the way out. The first / last frame of the shot counts as such an edge if the
    other edge is a real jump. Slow changes (walking in, turning, zooms) have no jump and are not reported."""
    from statistics import median
    fs = sorted(f for f, a in areas.items() if a and a > 0)
    loss = {}
    for f in fs:
        near = [areas[g] for g in fs if g != f and abs(g - f) <= PART_WINDOW]
        if len(near) >= PART_MIN_NEIGHBOURS:
            d = 1.0 - areas[f] / float(median(near))
            if d > PART_DROP:
                loss[f] = d

    def jump(i, j):                                          # None: outside the shot
        if i < 0 or j >= len(fs):
            return None
        a, b = areas[fs[i]], areas[fs[j]]
        return abs(a - b) / float(max(a, b)) > PART_STEP

    out, i = {}, 0
    while i < len(fs):
        if fs[i] not in loss:
            i += 1; continue
        j = i
        while j + 1 < len(fs) and fs[j + 1] in loss:
            j += 1
        edges = (jump(i - 1, i), jump(j, j + 1))
        if True in edges and False not in edges:
            out.update((f, round(loss[f], 3)) for f in fs[i:j + 1])
        i = j + 1
    return out


def absent_runs(reports: list) -> list:
    """[(first_frame, last_frame, n_reports)] of consecutive absent reports (score <= 0) between present ones."""
    rs = sorted(reports, key=lambda r: r["frame"])
    pres = [i for i, r in enumerate(rs) if r["object_score"] is not None and r["object_score"] > 0]
    runs, i = [], (pres[0] if pres else 0)
    while pres and i < pres[-1]:
        s = rs[i]["object_score"]
        if s is None or s > 0:
            i += 1; continue
        j = i
        while rs[j]["object_score"] is not None and rs[j]["object_score"] <= 0:
            j += 1
        runs.append((rs[i]["frame"], rs[j - 1]["frame"], j - i))
        i = j
    return runs


def review_frames(reports: list, keyed_frames, areas: dict = None, lost_max_gap: int = None,
                  own_frames=()) -> list:
    """reports: [{"frame", "object_score", "iou_pred"}], keyed_frames: frames that currently have a key,
    areas: optional {frame: shape area}; own_frames: frames keyed or corrected by the artist (never reported as a lost
    part: the artist decided that shape). Returns [(frame, level, reason), ...] sorted by frame;
    level is LOST or CHECK. Absent runs longer than `lost_max_gap` reports (default LOST_MAX_GAP) flag only their
    first and last frame (CHECK): real footage objects leave and return."""
    gap = LOST_MAX_GAP if lost_max_gap is None else lost_max_gap
    jumps = area_jumps(areas) if areas else {}
    parts = {f: d for f, d in part_losses(areas).items() if f not in set(own_frames)} if areas else {}
    keyed = set(keyed_frames)
    lost, edges = set(), {}
    for a, b, n in absent_runs(reports):
        if n <= gap:
            lost.update(r["frame"] for r in reports if a <= r["frame"] <= b)
        else:
            edges[a] = "object disappears here for %d frames (left the shot or hidden? check)" % n
            edges[b] = "object reappears after this frame (check the return)"
    out = []
    for r in sorted(reports, key=lambda r: r["frame"]):
        f, s, q = r["frame"], r["object_score"], r["iou_pred"]
        reasons, level = [], CHECK
        if f in lost:
            reasons.append("object lost between frames where it is visible"); level = LOST
        if f in parts:
            reasons.append("part of the object lost? shape %.0f%% smaller than on the frames around it" % (100 * parts[f]))
            level = LOST
        if f in edges:
            reasons.append(edges[f])
        if s is not None and abs(s) < OBJECT_SCORE_MARGIN:
            reasons.append("uncertain whether the object is visible (score %.2f)" % s)
        if q is not None and f in keyed and q < IOU_PRED_MIN:
            reasons.append("low predicted mask quality (%.2f)" % q)
        if f in jumps:
            reasons.append("shape area jumps %.0f%% against both neighbouring frames" % (100 * jumps[f]))
        if reasons:
            out.append((f, level, "; ".join(reasons)))
    return out


def summary(flags: list) -> str:
    """'lost 16-20, 22; check 15, 21' or ''."""
    lost = [f for f, lvl, _ in flags if lvl == LOST]
    check = [f for f, lvl, _ in flags if lvl == CHECK]
    parts = (["lost " + ranges(lost)] if lost else []) + (["check " + ranges(check)] if check else [])
    return "; ".join(parts)


def ranges(frames) -> str:
    """[3,4,5,9] -> '3-5, 9' for compact status messages."""
    fs = sorted(set(frames))
    if not fs:
        return ""
    parts, start, prev = [], fs[0], fs[0]
    for f in fs[1:] + [None]:
        if f is not None and f == prev + 1:
            prev = f; continue
        parts.append(str(start) if start == prev else "%d-%d" % (start, prev))
        if f is not None:
            start = prev = f
    return ", ".join(parts)
