# Guided-filter mattes: speed (DEF-014, T-128)

`compare.py`, synthetic plate with grain, one object that runs off the top and bottom of the frame. 4-core Linux
machine, Python 3.13, each timing one run in its own process.

| size | before | after | peak memory before | after |
|---|---|---|---|---|
| 1920x1080 | 2.6 s | 0.3 s | 0.96 GB | 0.27 GB |
| 4096x2160 | 17.1 s | 0.8 s | 3.46 GB | 0.82 GB |

Largest alpha difference between old and new: 6e-8 (32-bit rounding), for band/radius/eps 3/8/1e-4 (default),
12/8/1e-4, 3/30/1e-6 and 1/1/1e-4 at both sizes.

A whole matte frame through `render_mattes` (4096x2160, fit 1920x1080, EXR written; a stand-in store, random-noise
plate): 17.4 s -> 1.4 s; hard edges 0.2-0.3 s.

**What changed.** The 3x3 system of each pixel is solved in closed form instead of `np.linalg.solve`; window sums use
OpenCV's box filter; only 256 px tiles that contain edge pixels are computed, each with the 2 x radius surroundings
its result depends on.

**Not measured:** in Nuke, on Windows, on real plates. The gain depends on the outline: a long, detailed outline
touches more tiles.
