# Lost parts of an object: review rule for DEF-012 (2026-12-22)

**Result.** `st_roto.quality.part_losses` flags SHOT-118 (tiny) as *lost* on frames 16-19 and 21, the five frames
that failed badly (core IoU 0.71-0.72). It raises nothing on the other 19 object runs of the owner's seven green-screen
shots. Frame 20 is not flagged and should not be: it is right (0.96).

Reproduce with `python research/probes/2026-12-22_part_loss/evaluate.py`. It uses only numbers already in git
(T-068, T-082, T-126), so it needs no GPU, footage or Nuke. Runs inside Nuke: see Limits.

## Why the failure was missed

The old rule (`area_jumps`) compares a frame with its two neighbours and needs a change of more than 35 %.
* The loss on SHOT-118 is 27 %, so even a single such frame would have passed.
* The frames failed in a row, so the ones in the middle look like their neighbours.

## The rule

A run of frames is reported when all of this holds:
1. each frame's area is more than 15 % below the median of the frames up to 12 before and after it;
2. the area jumps by more than 20 % between two frames where the run starts, and again where it ends.

The first or last frame of the shot can stand in for one of the two jumps. Slow changes (walking in, turning) have no
jump and stay silent. Frames the artist keyed or corrected are never reported. The level is *lost*, so
**Re-track flagged** picks the object up.

## SA-V (51 sequences, 5,527 frames, true IoU known)

| Prompt | Frames flagged as part lost | of these wrong (IoU < 0.9) | of these badly wrong (IoU < 0.5) | Existing *lost* rule: badly wrong | New flags on frames with no flag before |
|---|---|---|---|---|---|
| box + click | 383 | 85 % | 30 % | 28 % | 166 |
| box | 390 | 84 % | 33 % | 27 % | 173 |
| 3 clicks | 414 | 87 % | 44 % | 25 % | 190 |
| 1 click | 396 | 85 % | 43 % | 27 % | 203 |

* Share of all frames that are wrong anyway: 52-61 % (IoU < 0.9), 19-38 % (IoU < 0.5).
* With box + click, flagged frames rise from 1,255 to 1,421 and the share of wrong frames that get a flag from 28 % to
  32 %.
* **Cost:** objects with at least one *lost* flag rise from 36 to 50 of 51, so on footage this hard "Re-track flagged"
  re-tracks nearly everything. SA-V is sampled at 6 frames per second, which makes jumps between frames larger than in
  a normal shot; the seven full-rate shots show no such rise.

## Choice of 15 % and 20 %

| Jump needed | SHOT-118 found | Other green-screen flags | SA-V box + click: flagged / wrong at 0.9 |
|---|---|---|---|
| 15 % | yes | SHOT-114, man walking in, 9 frames per model | 476 / 81 % |
| **20 %** | yes | none | 383 / 85 % |
| 25 % | yes, by 2 points | none | 259 / 91 % |
| 30 % | no | none | 217 / 91 % |

## Limits

* Chosen on the same data it is reported on; SHOT-118 is the only real case of this failure.
* **Frame 0 of SHOT-118 is still not flagged.** Its shape is only 6 % smaller than on the frames after it, which is
  normal motion for an area rule. Core IoU there is 0.89.
* **Something passing in front of the object gives false alarms.** The rule sees that the shape is smaller, not why. In
  Nuke on the synthetic shot with a bar crossing the object (2026-12-22): Track flagged 22-24 although the matte was
  right (IoU 0.983-0.992); the reverse re-track flagged 23 (really wrong, IoU 0.42) and 24 (right, 0.987). Kept as
  *lost*: on SA-V such flags are as often badly wrong as the older *lost* flags (30 % against 28 %).
* A loss longer than about 12 frames, a loss that starts or ends slowly, and one part swapped for another of the same
  size are not found.
