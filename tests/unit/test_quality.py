"""Review flags (st_roto.quality), key_reports op and its undo / subtree behaviour, schema v3."""
from st_roto import model as m, quality, views
from st_roto.commands import CommandBus
from st_roto.store import ProjectStore


def test_review_rules():
    reports = [{"frame": 14, "object_score": 1.09, "iou_pred": 0.95},
               {"frame": 15, "object_score": 0.96, "iou_pred": 0.93},
               {"frame": 16, "object_score": -0.07, "iou_pred": 0.5},
               {"frame": 17, "object_score": -3.0, "iou_pred": 0.4},
               {"frame": 18, "object_score": 4.0, "iou_pred": 0.6}]
    raw = quality.review_frames(reports, keyed_frames=[14, 15, 18])
    flags = {f: (lvl, why) for f, lvl, why in raw}
    assert 14 not in flags
    assert flags[15][0] == quality.CHECK and "uncertain" in flags[15][1]
    assert flags[16][0] == quality.LOST and "uncertain" in flags[16][1]
    assert flags[17][0] == quality.LOST and "uncertain" not in flags[17][1]
    assert flags[18][0] == quality.CHECK and "low predicted mask quality" in flags[18][1]
    assert quality.summary(raw) == "lost 16-17; check 15, 18"
    assert quality.ranges([3, 4, 5, 9, 11, 12]) == "3-5, 9, 11-12" and quality.ranges([]) == ""


def test_reports_undo_and_subtree(tmp_path):
    s = ProjectStore(str(tmp_path / "q.stroto")); bus = CommandBus(s)
    assert s.schema_version() >= 3                                  # key_reports exist from v3 on
    bus.execute({"op": "create_shot", "row": {"id": "S", "name": "sh"}})
    bus.execute({"op": "create_object", "row": {"id": "O", "shot_id": "S", "name": "o"}}, actor=m.ACTOR_AI)
    bus.execute({"op": "create_shape", "row": {"id": "P", "object_id": "O", "name": "o", "point_count": 2}}, actor=m.ACTOR_AI)
    bus.execute({"op": "batch", "ops": [
        {"op": "set_key", "shape_id": "P", "frame": 1, "points": [[0] * 6, [1] * 6]},
        {"op": "set_report", "shape_id": "P", "frame": 1, "object_score": 0.3, "iou_pred": 0.9},
        {"op": "set_report", "shape_id": "P", "frame": 2, "object_score": -2.0, "iou_pred": 0.2}]}, actor=m.ACTOR_AI)
    assert [r["frame"] for r in s.reports("P")] == [1, 2]
    assert [f for f, _, _ in views.review_for_object(s, "O")] == [1]
    bus.execute({"op": "delete_subtree", "object_id": "O"})
    assert s.reports("P") == []
    bus.undo()                                                  # reports come back with the subtree
    assert [r["frame"] for r in s.reports("P")] == [1, 2]
    bus.undo()                                                  # undo the AI batch: reports gone too
    assert s.reports("P") == [] and s.key("P", 1) is None
    s.close()


def test_area_jump_flags_confidently_wrong_frame():
    """T-078: a frame whose area drops by more than 35 % against both nearest present frames is flagged even with a
    confident score (the synthetic split frame: score 8.0, true IoU 0.42). Since DEF-012 such a drop is also a lost
    part, so its level is LOST (it was CHECK)."""
    from st_roto.quality import area_jumps, review_frames
    areas = {20: 25000.0, 21: 0.0, 22: 0.0, 23: 10766.0, 24: 25400.0, 25: 25200.0, 26: 24000.0}
    assert area_jumps(areas) == {23: 0.569}                      # lost frames (0) are skipped as neighbours
    reps = [{"frame": f, "object_score": 8.0, "iou_pred": 0.98} for f in (20, 23, 24, 25, 26)]
    flags = review_frames(reps, [20, 23, 24, 25, 26], areas)
    assert [(f, lvl) for f, lvl, _ in flags] == [(23, "lost")]
    assert area_jumps({1: 100.0, 2: 80.0, 3: 100.0}) == {}        # 20 % wobble: not flagged


def test_long_absence_flags_only_exit_and_return():
    """SA-V (T-068): long absent runs are mostly real exits -> only the edges get CHECK; short runs stay LOST."""
    from st_roto import quality
    reps = [{"frame": f, "object_score": (-5.0 if 10 <= f <= 39 or f in (50, 51) else 5.0), "iou_pred": 0.95}
            for f in range(60)]
    flags = {f: (lvl, why) for f, lvl, why in quality.review_frames(reps, [], lost_max_gap=16)}
    assert flags[10][0] == quality.CHECK and "disappears" in flags[10][1]
    assert flags[39][0] == quality.CHECK and "reappears" in flags[39][1]
    assert not any(f in flags for f in range(11, 39))                 # the 28 frames in between: not flagged
    assert flags[50][0] == quality.LOST and flags[51][0] == quality.LOST
    assert quality.absent_runs(reps) == [(10, 39, 30), (50, 51, 2)]


# ------------------------------------------------------------------ DEF-012: a part of the object lost for a while
def _recorded_areas(shot, model, name):
    """Shape areas ST-ROTO produced on the owner's green-screen shots (T-126; numbers only)."""
    import json
    import os
    p = os.path.join(os.path.dirname(__file__), "..", "..", "research", "probes", "2026-11-18_real_greenscreen",
                     "result_%s.json" % shot)
    rows = json.load(open(p))["tracking"][model]["per_frame"]
    return {r["frame"]: float(r["objects"][name]["area_px"]) for r in rows if r["objects"].get(name)}


def test_part_loss_found_on_the_real_shot_that_was_missed():
    a = _recorded_areas("SHOT-118", "tiny", "couple")
    assert sorted(quality.part_losses(a)) == [16, 17, 18, 19, 21]        # frame 20 is right (core IoU 0.96)
    reps = [{"frame": f, "object_score": 8.0, "iou_pred": 0.95} for f in a]
    assert quality.summary(quality.review_frames(reps, list(a), a)) == "lost 16-19, 21"
    assert quality.part_losses(_recorded_areas("SHOT-118", "large", "couple")) == {}      # that run was good


def test_part_loss_silent_on_the_other_real_shots():
    for shot, names in (("SHOT-112", ["woman"]), ("SHOT-113", ["woman"]), ("SHOT-114", ["woman", "man"]),
                        ("SHOT-115", ["woman"]), ("SHOT-116", ["woman"]), ("SHOT-117", ["woman", "man"])):
        for model in ("tiny", "large"):
            for n in names:
                a = _recorded_areas(shot, model, n)
                assert a and quality.part_losses(a) == {}, (shot, model, n)


def test_part_loss_runs_edges_and_slow_changes():
    def flat(changed):
        return {f: float(changed.get(f, 1000)) for f in range(40)}
    assert sorted(quality.part_losses(flat({f: 700.0 for f in range(10, 16)}))) == list(range(10, 16))
    assert sorted(quality.part_losses(flat({0: 700.0, 1: 700.0}))) == [0, 1]          # at the first frame
    assert sorted(quality.part_losses(flat({39: 700.0}))) == [39]                     # at the last frame
    assert quality.part_losses(flat({f: 900.0 for f in range(10, 16)})) == {}         # 10 %: normal motion
    assert quality.part_losses({f: 1000.0 - 25.0 * f for f in range(30)}) == {}               # walking away
    dip = {f: 1000.0 - 60.0 * max(0, 7 - abs(f - 20)) for f in range(40)}                     # turning sideways
    assert quality.part_losses(dip) == {}
    assert quality.part_losses({}) == {} and quality.part_losses({1: 10.0, 2: 5.0}) == {}


def test_part_loss_reaches_the_object_review_but_not_on_artist_frames(tmp_path):
    """Through the project: 'lost' (so 'Re-track flagged' picks the object up), except where the artist drew."""
    def square(side):
        return [[x, y, 0, 0, 0, 0] for x, y in ((0, 0), (side, 0), (side, side), (0, side))]
    s = ProjectStore(str(tmp_path / "q.stroto")); bus = CommandBus(s)
    bus.execute({"op": "create_shot", "row": {"id": "S", "name": "sh"}})
    bus.execute({"op": "create_object", "row": {"id": "O", "shot_id": "S", "name": "o"}}, actor=m.ACTOR_AI)
    bus.execute({"op": "create_shape", "row": {"id": "P", "object_id": "O", "name": "o", "point_count": 4}}, actor=m.ACTOR_AI)
    ops = []
    for f in range(20):
        ops.append({"op": "set_key", "shape_id": "P", "frame": f, "points": square(80 if 8 <= f <= 11 else 100)})
        ops.append({"op": "set_report", "shape_id": "P", "frame": f, "object_score": 8.0, "iou_pred": 0.95})
    bus.execute({"op": "batch", "ops": ops}, actor=m.ACTOR_AI)
    assert [(f, lvl) for f, lvl, _ in views.review_for_object(s, "O")] == [(f, quality.LOST) for f in range(8, 12)]
    bus.execute({"op": "set_key", "shape_id": "P", "frame": 9, "points": square(81)})     # the artist keeps it small
    assert [f for f, _, _ in views.review_for_object(s, "O")] == [8, 10, 11]
    s.close()
