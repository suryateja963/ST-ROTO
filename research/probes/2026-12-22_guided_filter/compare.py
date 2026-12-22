"""Guided-filter mattes before / after DEF-014: time, peak memory and difference on a synthetic plate.

  python compare.py time <matte.py> 4096 2160              one run in its own process (peak memory is per process)
  python compare.py diff <old matte.py> <new matte.py> 4096 2160
Old version: git show f057fbb:src/st_roto/matte.py > old_matte.py
"""
import importlib.util
import sys
import time

import cv2
import numpy as np


def load(path):
    spec = importlib.util.spec_from_file_location("matte_%d" % abs(hash(path)), path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def scene(w, h):
    """An ellipse that runs off the top and bottom of the frame, on a green background, with grain."""
    rng = np.random.default_rng(0)
    base = cv2.resize(rng.random((h // 40, w // 40, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    yy, xx = np.mgrid[:h, :w]
    mask = ((xx - w / 2) / (w * .4)) ** 2 + ((yy - h / 2) / (h * .55)) ** 2 < 1
    rgb = np.where(mask[..., None], base * .5 + .4, base * .3 + np.array([0, .5, 0], np.float32))
    return np.clip(rgb + rng.normal(0, .01, (h, w, 3)), 0, 1).astype(np.float32), mask


def main(a):
    w, h = int(a[-2]), int(a[-1])
    rgb, mask = scene(w, h)
    if a[0] == "time":
        m = load(a[1])
        t = time.time()
        m.refine_alpha(rgb, mask)
        t = time.time() - t
        try:
            import resource
            peak = "%.2f GB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)       # Linux: kB
        except ImportError:
            peak = "not measured"
        print("%dx%d  %.2f s  peak %s" % (w, h, t, peak))
    else:
        old, new = load(a[1]), load(a[2])
        for band, radius, eps in ((3, 8, 1e-4), (12, 8, 1e-4), (3, 30, 1e-6), (1, 1, 1e-4)):
            d = np.abs(old.refine_alpha(rgb, mask, band, radius, eps) - new.refine_alpha(rgb, mask, band, radius, eps))
            print("%dx%d band %d radius %d eps %g: max difference %.1e" % (w, h, band, radius, eps, d.max()))


if __name__ == "__main__":
    main(sys.argv[1:])
