"""Model-free soft edges for a hard shape (matting step 1, docs/RESEARCH_2026-11-16_MATTING.md). numpy + OpenCV.

`refine_alpha(rgb, mask)`: the shape's hard mask decides what is surely inside / outside; only a band of
`band` pixels around its edge becomes soft, computed with the colour guided filter (He, Sun, Tang, "Guided Image
Filtering", ECCV 2010 / TPAMI 2013) using the plate as guide. Edges follow colour boundaries the shape missed by a
pixel or two, and partially covered pixels get partial alpha. This is an algorithm, no learned weights: it needs no
licence decision (OQ-22). It does NOT recover individual hair strands far outside the shape; that needs a learned
matting model plugged into the same mask -> band -> alpha pipeline.

Works on tiles along the edge, so cost scales with the length of the object's outline, not the frame size.
"""
from __future__ import annotations

import numpy as np

FEATHER_WIDTH = 0.92      # Nuke's ramp ends at ~0.92 x the feather value (research/probes/2026-11-16_feather)


def box_sum(x: np.ndarray, r: int) -> np.ndarray:
    """Sum over a (2r+1)x(2r+1) window (clipped at the borders). x: (H, W[, C]) -> float64."""
    import cv2
    return cv2.boxFilter(np.asarray(x, np.float64), -1, (2 * r + 1, 2 * r + 1), normalize=False,
                         borderType=cv2.BORDER_CONSTANT)          # constant 0 outside = clipped window


def box_mean(x: np.ndarray, r: int) -> np.ndarray:
    n = box_sum(np.ones(x.shape[:2]), r)
    return box_sum(x, r) / n.reshape(n.shape + (1,) * (x.ndim - 2))


def guided_filter(guide: np.ndarray, src: np.ndarray, r: int = 4, eps: float = 1e-3) -> np.ndarray:
    """Colour guided filter. guide (H, W, 3) float, src (H, W) float -> (H, W) float64. The 3x3 system of each pixel
    is solved in closed form (symmetric matrix, cofactors): several times faster than np.linalg.solve (DEF-014)."""
    I = np.asarray(guide, np.float64)
    p = np.asarray(src, np.float64)
    n = box_sum(np.ones(p.shape), r)

    def mean(x):
        return box_sum(x, r) / (n if x.ndim == 2 else n[..., None])

    mI, mp = mean(I), mean(p)
    c0, c1, c2 = np.moveaxis(mean(I * p[..., None]) - mI * mp[..., None], -1, 0)
    R, G, B = np.moveaxis(I, -1, 0)
    mR, mG, mB = np.moveaxis(mI, -1, 0)
    rr, rg, rb = mean(R * R) - mR * mR + eps, mean(R * G) - mR * mG, mean(R * B) - mR * mB
    gg, gb, bb = mean(G * G) - mG * mG + eps, mean(G * B) - mG * mB, mean(B * B) - mB * mB + eps
    k00, k01, k02 = gg * bb - gb * gb, rb * gb - rg * bb, rg * gb - rb * gg
    k11, k12, k22 = rr * bb - rb * rb, rg * rb - rr * gb, rr * gg - rg * rg
    det = rr * k00 + rg * k01 + rb * k02                          # > 0: covariance + eps * identity
    a = np.stack([k00 * c0 + k01 * c1 + k02 * c2, k01 * c0 + k11 * c1 + k12 * c2,
                  k02 * c0 + k12 * c1 + k22 * c2], -1) / det[..., None]
    b = mp - (a * mI).sum(-1)
    return (mean(a) * I).sum(-1) + mean(b)


def edge_band(mask: np.ndarray, band: int) -> np.ndarray:
    """Pixels within `band` (square window) of the mask edge: the window holds both inside and outside pixels."""
    m = box_mean(np.asarray(mask, np.float64), band)
    return (m > 1e-9) & (m < 1 - 1e-9)


def key_points_at(keys: list, frame: int):
    """Shape points at `frame` from its stored keys (sorted by frame): the key itself, a LINEAR blend of the two
    neighbouring keys, or the first/last key held outside the keyed range. -> (points, how) with how in
    {"key", "interpolated", "held"}, or (None, None) without keys. Linear blending differs from Nuke's own curve
    interpolation between sparse keys; AI-tracked shapes are keyed on every frame, so it only matters for sparse,
    hand-animated shapes (reported to the user)."""
    if not keys:
        return None, None
    frames = [k["frame"] for k in keys]
    if frame <= frames[0] or frame >= frames[-1]:
        k = keys[0] if frame <= frames[0] else keys[-1]
        return k["points"], ("key" if k["frame"] == frame else "held")
    for a, b in zip(keys, keys[1:]):
        if a["frame"] == frame:
            return a["points"], "key"
        if a["frame"] < frame < b["frame"] and len(a["points"]) == len(b["points"]):
            t = (frame - a["frame"]) / float(b["frame"] - a["frame"])
            pa, pb = np.asarray(a["points"], np.float64), np.asarray(b["points"], np.float64)
            return ((1 - t) * pa + t * pb).tolist(), "interpolated"
        if a["frame"] < frame < b["frame"]:
            return a["points"], "held"                     # point count changed between keys: hold
    return keys[-1]["points"], "key"


def object_mask(store, object_id: str, frame: int, height: int, width: int):
    """Hard mask (bool H x W) of all shapes of an object at `frame` (union), exact pixel-centre rasterisation of
    the stored splines. -> (mask, {shape name: how}) — see key_points_at."""
    from .geometry import Anchor, rasterize_spline
    mask = np.zeros((height, width), bool)
    how = {}
    for s in store.shapes(object_id):
        pts, h = key_points_at(store.keys(s["id"]), frame)
        how[s["name"]] = h
        if pts:
            a = [Anchor(p=np.array(p[:2]), h_in=np.array(p[2:4]), h_out=np.array(p[4:6]), corner=False) for p in pts]
            mask |= rasterize_spline(a, height, width)
    return mask, how


EDGE_TILE = 256           # px; refine_alpha skips tiles without edge pixels


def refine_alpha(rgb: np.ndarray, mask: np.ndarray, band: int = 3, radius: int = 8, eps: float = 1e-4) -> np.ndarray:
    """Hard mask + plate -> soft alpha (H, W) float32 in [0, 1]. Outside the edge band alpha equals the mask.

    rgb: (H, W, 3) float plate in a perceptual-ish encoding (display-referred works best; the guided filter is
    sensitive to colour differences, which are compressed in scene-linear darks). mask: (H, W) bool or {0,1}.
    band: half-width in pixels of the zone that may become soft; radius/eps: guided-filter window and smoothness.
    Defaults = best mean result on known-alpha composites (research/probes/2026-11-16_matting: SAD 0.59x the hard
    shape's on average; soft edge 0.44x, motion blur 0.35x, 2 px offset edge 0.70x, missed hair 0.86x). The best
    setting differs per scene, so hosts expose band/radius to the artist.
    """
    mask = np.asarray(mask) > 0.5
    alpha = mask.astype(np.float32)
    zone = edge_band(mask, band)
    if not zone.any():
        return alpha
    h, w = mask.shape
    pad = 2 * radius                                          # a pixel's result depends on this neighbourhood only
    for y in range(0, h, EDGE_TILE):
        for x in range(0, w, EDGE_TILE):
            z = zone[y:y + EDGE_TILE, x:x + EDGE_TILE]
            if not z.any():
                continue
            y0, x0 = max(0, y - pad), max(0, x - pad)
            y1, x1 = min(h, y + EDGE_TILE + pad), min(w, x + EDGE_TILE + pad)
            q = guided_filter(rgb[y0:y1, x0:x1, :3], mask[y0:y1, x0:x1], radius, eps)
            q = q[y - y0:y - y0 + z.shape[0], x - x0:x - x0 + z.shape[1]]
            alpha[y:y + EDGE_TILE, x:x + EDGE_TILE][z] = np.clip(q[z], 0.0, 1.0)
    return alpha


def feathered_alpha(points, feather_x, feather_y, falloff, height, width, width_factor=FEATHER_WIDTH,
                    per_segment=16):
    """APPROXIMATION of Nuke Roto's shape feather for ST-ROTO's own EXR mattes (T-073): 1 inside the spline,
    outside (1 - d / (width_factor * feather))^falloff with d the distance to the spline (per axis in units of
    feather_x / feather_y when they differ), 0 beyond. Measured against Nuke's render (tests/nuke
    test_feather_and_rotopaint, research/probes/2026-11-16_feather): the 50 % contour matches within ~1 px in
    every direction and the area within 0.3 %, but the ramp's tails differ (mean |error| ~0.11 inside the feather
    band): Nuke's ramp depends on the control points. Nuke stays authoritative: for exact feathered mattes render
    the ST_Roto output in Nuke. (A 'feather curve from offset control points' model was tried and was not better.)"""
    from .geometry import Anchor, rasterize_spline, sample_spline
    a = [Anchor(p=np.array(p[:2]), h_in=np.array(p[2:4]), h_out=np.array(p[4:6]), corner=False) for p in points]
    inside = rasterize_spline(a, height, width)              # the same exact raster as the hard mattes
    alpha = inside.astype(np.float32)
    fx, fy = max(0.0, float(feather_x)), max(0.0, float(feather_y))
    if fx <= 0 and fy <= 0:
        return alpha
    fx, fy = (fx or fy) * width_factor, (fy or fx) * width_factor
    poly = sample_spline(a, per_segment)                      # coarser polyline: distances only
    x0 = int(max(0, np.floor(poly[:, 0].min() - fx - 1))); x1 = int(min(width, np.ceil(poly[:, 0].max() + fx + 1)))
    y0 = int(max(0, np.floor(poly[:, 1].min() - fy - 1))); y1 = int(min(height, np.ceil(poly[:, 1].max() + fy + 1)))
    if x1 <= x0 or y1 <= y0:
        return alpha
    ys, xs = np.mgrid[y0:y1, x0:x1]
    out = ~inside[y0:y1, x0:x1]
    q = np.stack([poly[:, 0] / fx, poly[:, 1] / fy], 1)
    d = _dist_to_polyline((xs[out] + 0.5) / fx, (ys[out] + 0.5) / fy, q)
    v = np.clip(1.0 - d, 0.0, 1.0) ** float(falloff if falloff and falloff > 0 else 1.0)
    sub = alpha[y0:y1, x0:x1]
    sub[out] = v.astype(np.float32)
    alpha[y0:y1, x0:x1] = sub
    return alpha


def object_alpha(store, object_id: str, frame: int, height: int, width: int):
    """Like object_mask but float alpha that includes each shape's feather (max over shapes). -> (alpha, how,
    feathered: bool)."""
    alpha = np.zeros((height, width), np.float32)
    how, feathered = {}, False
    for s in store.shapes(object_id):
        pts, h = key_points_at(store.keys(s["id"]), frame)
        how[s["name"]] = h
        if not pts:
            continue
        fx, fy, ff = float(s.get("feather_x") or 0), float(s.get("feather_y") or 0), float(s.get("feather_falloff") or 1)
        feathered |= fx > 0 or fy > 0
        alpha = np.maximum(alpha, feathered_alpha(pts, fx, fy, ff, height, width))
    return alpha, how, feathered


def _dist_to_polyline(px, py, poly):
    a0, a1 = poly, np.roll(poly, -1, axis=0)
    seg = a1 - a0
    seg_len2 = np.maximum((seg ** 2).sum(1), 1e-12)
    d = np.empty(len(px))
    for i in range(0, len(px), 8192):                       # chunked: pixels x segments
        cx, cy = px[i:i + 8192, None], py[i:i + 8192, None]
        t = np.clip(((cx - a0[:, 0]) * seg[:, 0] + (cy - a0[:, 1]) * seg[:, 1]) / seg_len2, 0, 1)
        dx = cx - (a0[:, 0] + t * seg[:, 0]); dy = cy - (a0[:, 1] + t * seg[:, 1])
        d[i:i + 8192] = np.sqrt((dx ** 2 + dy ** 2).min(1))
    return d



# ------------------------------------------------------------------------------------------------ refinement (T-099)
def _disk(r):
    import cv2
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def offset_alpha(alpha, px: int):
    """Grow (px > 0, dilation) or shrink (px < 0, erosion) a matte by |px| pixels with a round kernel (REQ-12-10/11).
    Works on soft mattes too (grey-scale morphology). 0 = unchanged."""
    px = int(round(px))
    a = np.asarray(alpha, np.float32)
    if px == 0:
        return a
    import cv2
    return (cv2.dilate if px > 0 else cv2.erode)(a, _disk(abs(px)))


def blur_edge(alpha, px: float):
    """Feather the matte edge with a Gaussian of sigma `px` pixels (REQ-12-12). Inside/outside far from an edge stay
    1/0. 0 = unchanged."""
    a = np.asarray(alpha, np.float32)
    if px <= 0:
        return a
    import cv2
    return np.clip(cv2.GaussianBlur(a, (0, 0), float(px)), 0.0, 1.0)


def core_edge(alpha, width: int):
    """Core matte (the matte eroded by `width` px: surely inside) and edge matte (alpha - core: the band where edge
    work happens), both in [0, 1] (REQ-12-09 'multiple matte channels')."""
    a = np.asarray(alpha, np.float32)
    core = offset_alpha(a, -abs(int(width)))
    return core, np.clip(a - core, 0.0, 1.0)


RGB_MODES = ("premultiplied", "straight", "premultiplied, decontaminated", "straight, decontaminated")


def rgb_mode_parts(mode: str):
    """'premultiplied, decontaminated' -> ('premultiplied', True). Raises ValueError for unknown modes."""
    if mode not in RGB_MODES:
        raise ValueError("unknown RGB mode %r" % mode)
    conv, _, extra = mode.partition(",")
    return conv.strip(), extra.strip() == "decontaminated"


def foreground_rgb(rgb, alpha, mode: str, spill: str = None):
    """Foreground colour for a matte (REQ-12-01..04, T-099; T-115): 'premultiplied' = colour x alpha, 'straight' =
    colour unmultiplied. '..., decontaminated': the colour of soft-edge pixels is recovered from the compositing
    equation (`decontaminate`), else it is the plate's (which still contains the old background). spill: None,
    'auto' (screen colour judged from the background), 'green' or 'blue' -> `despill` of the foreground colour.
    The convention is written into the file, never implied."""
    conv, decont = rgb_mode_parts(mode)
    rgb = np.asarray(rgb, np.float32)
    a = np.asarray(alpha, np.float32)
    fg = decontaminate(rgb, a) if decont else rgb
    if spill and spill != "none":
        colour = spill_colour_of(rgb, a) if spill == "auto" else spill
        if colour:
            fg = despill(fg, colour)
    return fg * a[..., None] if conv == "premultiplied" else fg


# ------------------------------------------------------------------------------------------------ edge colour (T-115)
def _push_fill(rgb, weight, sigmas=(2.0, 6.0, 18.0, 54.0)):
    """Normalised convolution: fill every pixel with the weighted local mean of the pixels where `weight` > 0,
    using the smallest blur that reaches it (coarser blurs only fill what finer ones could not)."""
    import cv2
    rgb = np.asarray(rgb, np.float32)
    w = np.asarray(weight, np.float32)
    out = np.zeros_like(rgb)
    have = np.zeros(w.shape, np.float32)
    for s in sigmas:
        num = cv2.GaussianBlur(rgb * w[..., None], (0, 0), s)
        den = cv2.GaussianBlur(w, (0, 0), s)
        ok = (den > 1e-3) & (have < 0.5)
        out[ok] = num[ok] / den[ok][:, None]
        have[ok] = 1.0
    if not (have > 0.5).all():                                 # nothing reachable: global mean of the source
        m = (rgb * w[..., None]).reshape(-1, rgb.shape[2]).sum(0) / max(float(w.sum()), 1e-6)
        out[have < 0.5] = m
    return out


def estimate_layers(rgb, alpha, lo=0.02, hi=0.98):
    """(foreground estimate, background estimate) colours everywhere: the plate's colour pushed out from pixels that
    are surely foreground (alpha >= hi) / surely background (alpha <= lo)."""
    a = np.asarray(alpha, np.float32)
    return _push_fill(rgb, (a >= hi).astype(np.float32)), _push_fill(rgb, (a <= lo).astype(np.float32))


def decontaminate(rgb, alpha, lo=0.02, hi=0.98, solve_from=0.05, solve_full=0.3):
    """Edge decontamination / edge colour recovery (REQ-12, T-115): the foreground colour F of soft-edge pixels from
    the compositing equation I = a F + (1 - a) B, with B estimated from the nearby background; where alpha is small
    the solve is unstable, so F blends towards the colour pushed out from the solid foreground. Pixels with alpha
    >= hi keep the plate colour; F is not defined where alpha = 0 (the solid-foreground estimate is used there).
    Returns straight (un-premultiplied) foreground RGB."""
    I = np.asarray(rgb, np.float32)
    a = np.clip(np.asarray(alpha, np.float32), 0.0, 1.0)
    F_hat, B_hat = estimate_layers(I, a, lo, hi)
    safe = np.maximum(a, 1e-3)[..., None]
    F_solve = (I - (1.0 - a)[..., None] * B_hat) / safe
    top = max(float(I.max()), 1.0) * 2.0
    F_solve = np.clip(F_solve, 0.0, top)
    w = np.clip((a - solve_from) / (solve_full - solve_from), 0.0, 1.0)[..., None]
    F = w * F_solve + (1.0 - w) * F_hat
    solid = (a >= hi)[..., None]
    return np.where(solid, I, F).astype(np.float32)


SPILL_CHANNELS = {"green": 1, "blue": 2}


def despill(rgb, colour: str = "green", limit: str = "average", amount: float = 1.0):
    """Spill correction (REQ-12, T-115): the screen colour's channel is limited by the other two ('average' = (R+B)/2
    for green, (R+G)/2 for blue; 'max' = the larger of them - gentler). `amount` 0..1 blends the correction. Applied
    to foreground colour only (never to alpha). Note: genuinely green (or blue) foreground colours are reduced too -
    the classic limitation of channel-limit despill."""
    if colour not in SPILL_CHANNELS:
        raise ValueError("spill colour must be one of %s" % ", ".join(SPILL_CHANNELS))
    c = np.array(rgb, np.float32, copy=True)
    k = SPILL_CHANNELS[colour]
    o = [i for i in range(3) if i != k]
    lim = 0.5 * (c[..., o[0]] + c[..., o[1]]) if limit == "average" else np.maximum(c[..., o[0]], c[..., o[1]])
    fixed = np.minimum(c[..., k], lim)
    c[..., k] = c[..., k] + float(amount) * (fixed - c[..., k])
    return c


def spill_colour_of(rgb, alpha, lo=0.02):
    """'green' or 'blue': the screen colour judged from the background pixels (alpha <= lo), or None if the
    background is not dominated by either."""
    a = np.asarray(alpha, np.float32)
    bg = np.asarray(rgb, np.float32)[a <= lo]
    if bg.size == 0:
        return None
    m = bg.reshape(-1, bg.shape[-1])[:, :3].mean(0)
    if m[1] > 1.2 * max(m[0], m[2]):
        return "green"
    if m[2] > 1.2 * max(m[0], m[1]):
        return "blue"
    return None
