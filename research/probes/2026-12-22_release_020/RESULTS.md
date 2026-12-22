# Release 0.2.0 check on Windows with Nuke 17.1v3 Non-commercial (2026-12-22)

Tested: `main` at 1d5c62a, on the RTX 5060 laptop. Product code and tests were not changed.

**Second run, commit 335c33a** (test expectation corrected in T-131, same product code, `MANUAL.md` changed):
the full acceptance run passes, `docs/acceptance/run_2026-12-22T223546Z.md`: unit, 48 of 48 headless Nuke tests, 8 of 8
GUI probes, installer, offline. The zip and the exe were built again from that commit (see "Built files"). The table
and the sections below describe the first run unless they say otherwise.

| Item | Result |
|---|---|
| Unit tests | pass: 324 passed, 1 skipped |
| Acceptance run (`docs/acceptance/run_2026-12-22T215703Z.md`) | **FAIL**: 1 of 48 headless Nuke tests. Defects, unit, GUI (8 of 8), installer and offline pass |
| 4a: projects in `SC010 #2` and `take%25A` | pass |
| 4b: SHOT-118 tiny, review flags | pass |
| 4c: guided mattes at 4K | pass: 2.2 s per frame, before 17.0 s |
| 4d: network-drive warning on a UNC path | pass |
| 5: build of the 0.2.0 files | pass |
| 6a: install 0.1.0 | known 0.1.0 bug seen, then pass with a UTF-8 `init.py` |
| 6b: upgrade to 0.2.0 | pass |
| 6c: reinstall 0.2.0 | pass |
| 6d: roll back to 0.1.0 | pass |
| 6e: uninstall | pass |

## The failing test

`test_review_flags_reverse` failed in the run and again when run alone (only this test was repeated, not the whole
headless step), with the same frames both times. It expects *lost* to equal the frames where the object is absent
(16-20 and 22). The new rule `quality.part_losses` also marks 23 and 24. Compared with the exact masks of the synthetic
shot (`flags_vs_truth.py`):

| Frame | IoU | true area (px) | shape area (px) | Verdict |
|---|---|---|---|---|
| 23 | 0.42 | 25,418 | 10,796 | the shape is wrong: the flag is right |
| 24 | 0.987 | 28,346 | 28,245 | the shape is right: a false *lost*. The occluder hides part of the object |

`test_deep_node` and `gui_viewer_clicks.py` are part of the run and pass.

## Audit fixes (step 4)

**4a, DEF-015.** Create a project with an object and one key, close it, open it through an ST_Roto node in a new Nuke
process. In both folders the content was identical, the check was "ok" and there was no `.damaged` file. Control: the
installed 0.1.0 code loses the content in `SC010 #2` (empty project, file moved to `.damaged.<time>`).

**4b, DEF-012.** `run_shot.py`, SHOT-118, tiny model: couple *lost* on 16-19 and 21, no *check*; crew no flags. These are
the expected frames. Frame 0 is still not flagged (known). The IoU against the keyed reference was not measured again.

**4c, DEF-014.** SHOT-114 (4096x2160, two people), frames 18, 40, 60, 80 and 100, shapes from the run of 2026-11-18,
`render_mattes` in Nuke with EXRs at 1920x1012, nothing else running:

| Code | s per frame | mean | of which the filter |
|---|---|---|---|
| f057fbb filter | 17.6, 14.4, 18.2, 18.0, 16.5 | 17.0 | 16.1 |
| 0.2.0 | 2.0, 2.2, 2.4, 2.2, 2.2 | 2.2 | 1.2 |

Largest alpha difference: 6e-8. SHOT-118 through the Render mattes button function: 51.7 s for 22 frames (installer
tests ran at the same time). With decontamination and despill it took 132.5 s, 6.0 s per frame; there is no earlier
figure for that setting to compare with.

**4d, DEF-018.** The administrative share of this computer was reachable without changing a setting. The project was
created and reopened through it with its content, and the node status shows the network-drive warning. This is the same
machine, not a real server; a mapped drive letter was not tried.

## Built files (step 5)

| File | Bytes | SHA-256 |
|---|---|---|
| `ST-ROTO-Setup.exe` | 7,222,424 | `d4e1d45f4321498d28aa133af2670e25516d968ce35dc79d69afd1b9a7c71c12` |
| `ST-ROTO-0.2.0.zip` | 672,304,013 | `c53c0846bae11862df2ced83a62a4d0ce7d396c52257a83e15d79b57a84e7cf3` |
| `ST-ROTO-model-sam2.1-hiera-large.zip` | 2,045,556,195 | `b3ededb05e4eef43bb6141a4a286b059611c348928cf1b61c740211a385f3dd1` |
| `ST-ROTO-model-vitmatte-small-composition-1k.zip` | 103,912,063 | `a83a88911ec908191deaeaf57df9045a01ecac3f371b8e03f60d7762422ae188` |

The model zips have the size of the 0.1.0 ones but another checksum: each package records its build time. The
exe and the main zip are built from 335c33a, the model zips from 1d5c62a (their contents did not change). Any later
change to the code, `MANUAL.md` or `INSTALL.md` needs a new build.

Check of these files (`installer_cycle.py g`): a first install with the model zips beside it over the Windows-1252
`init.py`, 22 s. Status shows 0.2.0 with the tiny, large and ViTMatte models, all 1,981 files match
`INSTALL_MANIFEST.json`, and after uninstall `init.py` is byte for byte the original and the install folder is gone.
Upgrade, reinstall and rollback (next section) were run with the first build (exe `144d26a9...`, zip `23c03058...`) and
not repeated; Nuke was not started from this second build.

## Install, upgrade, roll back (step 6)

Built exe files, temporary `--base` / `--home`. The artist's `init.py` is Windows-1252 with accented letters in a comment
and CRLF line ends. It starts with `# -*- coding: cp1252 -*-`: **without that line Nuke 17.1 itself stops with a
SyntaxError and exits, with or without ST-ROTO** (measured).

* **a.** The 0.1.0 exe stops with `UnicodeDecodeError` after copying the files: a `0.1.0` folder stays behind, not
  registered; `init.py` is untouched. With a plain UTF-8 `init.py` it installs with the large and ViTMatte models. The
  Windows-1252 text was then put back, followed by the block 0.1.0 had written.
* **b.** Upgrade from a folder with only the 0.2.0 exe and main zip, 15 s: both separate models carried over, 1,981
  files match their checksums, the 0.1.0 project opens with its content, Nuke loads the 0.2.0 copy and tracks 5 frames
  on the GPU with tiny and with large.
* **c.** Reinstall, 20 s: both models still there, all checksums match, previous version still 0.1.0.
* **d.** Rollback with the 0.2.0 exe: active 0.1.0, project opens, Nuke loads and tracks with the 0.1.0 copy.
* **e.** Uninstall: `init.py` is byte for byte the original, install folder gone, project kept.
* **Extra.** First install of 0.2.0 straight over the Windows-1252 file: works, `init.py.before-st-roto` equals the
  original, and uninstall restores it byte for byte.

The exe has no `verify` command, so `installer_cycle.py` checks every file against `INSTALL_MANIFEST.json` itself.

## Not tested

Another computer, another Nuke version, a real file server, the double-click menu of the exe (it works on the real user
folders), `repair`, a damaged separate model, AMD / Intel GPUs with the installed copy, and `init.py` changed by the
artist after the install.

## Side effects and slips

* The acceptance GUI probes run with the real user folder: Nuke rewrote its own `recent_files` there. `init.py` in it is
  unchanged, and ST-ROTO is not installed there.
* The first run of stage a failed to create the project because my script had not made its folder. Only that part was
  repeated (`a_project`).

## Scripts

Run with the project venv, `-I`; output goes to `tmp/accept_020/`. `audit_paths.py` (4a, 4d), `audit_footage.py` with
`matte_job.py` (4b, 4c; needs the local plates and the tracked project of T-126), `installer_cycle.py init a b c d e f g`
(6), `flags_vs_truth.py <project of the failing test>`; `common.py` and `nuke_job.py` are shared.
