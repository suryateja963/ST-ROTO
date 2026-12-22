# Python instead of C++: Deep and viewer clicks (T-130) — 2026-12-23

Nuke 17.1v3 Non-commercial, Windows 11. Deep: headless, results read back from deep EXRs. Clicks: GUI, Qt events sent to
the viewer widget; the true position was read from the plate's own colour, not from the sampler.

| Feature planned in C++ (D-011) | Python in Nuke | Status |
|---|---|---|
| AI inside the Nuke process | yes (ONNX Runtime package) | in use since T-044 |
| Pixels out of Nuke | yes, through a float TIFF (0.02–0.04 s per frame) | in use (D-030) |
| Deep keep / holdout / depth range | yes, with Nuke's own Deep nodes | ST_RotoDeep |
| Click / box directly in the viewer | yes, through Nuke's colour sampler | Click include / exclude |
| Custom drawing over the viewer image | no (T-111) | not built |

## Deep

`DeepRecolor` writes the flat matte into every sample; `DeepExpression` multiplies by it. Two samples of alpha 0.5 at depth
1 and 2, alpha of each after the operation:

| Matte | keep | hold out | hold out, depth 1.5–3.5 |
|---|---|---|---|
| 0 | 0, 0 | 0.5, 0.5 | 0.5, 0.5 |
| 0.5 | 0.25, 0.25 | 0.25, 0.25 | 0.5, 0.25 |
| 1 | 0.5, 0.5 | 0, 0 | 0.5, 0 |

Sample count, front / back depth, `forward.u` and metadata were unchanged, also on a four-sample stream with a volumetric,
a glowing (alpha 0) and an opaque sample. `test_deep_node`: largest error 0.000049.

**Flattening.** At matte 0.5, keep flattens to alpha 0.4375; flat image × matte is 0.375. They agree at 0 and 1.

**Rejected:** `DeepMerge2` holdout (scales extra channels, drops samples), `DeepRecolor` with target alpha (every sample gets
the same colour), a matte input on `DeepColorCorrect(2)`, `DeepExpression` or `DeepMask` (no effect), `DeepHoldout(2)` (flat output).

## Viewer clicks

`x = W/2 · (1 + bx)`, `y = H/2 + by · W · pa / 2` (y up), with `bx, by` from the Viewer knob `colour_sample_bbox`.

| Plate | Checks | Worst error |
|---|---|---|
| 1280x720 | 12 / 12 | 1.8 px |
| 2048x858 | 12 / 12 | 1.4 px |
| 640x540, pixel aspect 2 | 12 / 12 | 1.1 px |
| 1280x720, proxy mode | 12 / 12 | 1.5 px |

Positions were compared modulo 256 px. One proxy run on an overloaded laptop made two points from one click; it passed when
run alone. The cause is not proven.

## Not tested

Real deep renders, speed, a person's own mouse clicks, the two buttons themselves (the test calls `arm()`), several viewers,
stereo views, other Nuke versions and editions.
