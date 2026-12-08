"""The visible screen border: fitting it, saving/loading border.yaml, and masks."""
import cv2
import numpy as np
import yaml
from scipy.interpolate import CubicSpline
from scipy.ndimage import binary_fill_holes

from . import CurvedPointsError

CORNER_NAMES = ('top_left', 'top_right', 'bottom_right', 'bottom_left')
SIDES = (('top', 0, 1), ('right', 1, 2), ('bottom', 2, 3), ('left', 3, 0))  # corner index pairs, editor order


def screen_region(sm):
    """Rough screen area from a (blurred) variation image: the largest high-variation region, holes filled.

    Also returns the screen/bezel variation threshold.
    """
    s8 = cv2.normalize(sm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    level, m = cv2.threshold(s8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    region = binary_fill_holes(lab == biggest).astype(np.uint8) * 255
    region = cv2.morphologyEx(region, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    thr = sm.min() + level / 255 * (sm.max() - sm.min())
    return region, thr


def _sample(img, pts, interp):
    return cv2.remap(img, pts[:, 0].astype(np.float32)[None], pts[:, 1].astype(np.float32)[None],
                     interp, borderValue=0).ravel()


def fit_border(std, box, corners, n_rays=40, degree=3, far_out=120, far_in=80, window=6):
    """Fit a smooth curve to each side of the visible screen.

    The game picture changes constantly while the bezel doesn't, so the screen
    is where per-pixel variation (std, cropped to box) is high. For each side,
    between its two picked corners, short lines are cast across the edge. Each
    first finds roughly where it enters the screen area (from far outside, so
    strongly bulging edges are found), then the exact sub-pixel point where the
    variation crosses the screen/bezel threshold near there. A low-order curve
    is fitted to the outer envelope of those hits: glare and static dark
    patches only push hits inward, so they're ignored, and no border points are
    placed where there are no good hits nearby (e.g. under glare).

    Returns {side: points along the side, ordered as the editor expects}.
    """
    sm = cv2.GaussianBlur(std.astype(np.float32), (0, 0), 2)
    region, thr = screen_region(sm)
    origin = np.array([box[0], box[1]], dtype=np.float64)
    center = corners.mean(0)
    coarse_steps = np.arange(-far_out, far_in, 1.0)
    fine_steps = np.arange(-window, window, 0.25)
    sides = {}
    for name, i, j in SIDES:
        a, b = corners[i], corners[j]
        along = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-along[1], along[0]])
        if np.dot(center - a, normal) < 0:
            normal = -normal  # point inward
        ts = np.linspace(0.12, 0.88, n_rays)
        hits_t, hits_d = [], []
        for t in ts:
            base = a + t * (b - a) - origin
            inside = _sample(region, base + coarse_steps[:, None] * normal, cv2.INTER_NEAREST) > 0
            if inside[0] or not inside.any():
                continue
            rough = coarse_steps[np.argmax(inside)]
            steps = rough + fine_steps
            vals = _sample(sm, base + steps[:, None] * normal, cv2.INTER_LINEAR)
            k = np.argmax(vals >= thr)
            if vals[0] >= thr or vals[k] < thr:
                d = rough
            else:
                f = (thr - vals[k - 1]) / max(vals[k] - vals[k - 1], 1e-6)
                d = steps[k - 1] + f * (steps[k] - steps[k - 1])
            hits_t.append(t)
            hits_d.append(d)
        hits_t, hits_d = np.array(hits_t), np.array(hits_d)
        if len(hits_t) < degree + 3:
            raise CurvedPointsError(f'could not find the {name} edge of the screen; edit the border by hand')
        # The true edge is the outermost smooth curve through most hits. RANSAC: try
        # curves through random hit subsets, score by hits on the curve minus a
        # penalty for hits outside it.
        rng = np.random.default_rng(0)
        best_score, keep = -np.inf, None
        for _ in range(300):
            pick = rng.choice(len(hits_t), degree + 1, replace=False)
            c = np.polyfit(hits_t[pick], hits_d[pick], degree)
            r = hits_d - np.polyval(c, hits_t)  # positive = inward of the curve
            score = (np.abs(r) <= 1.5).sum() - 3 * (r < -1.5).sum()
            if score > best_score:
                best_score, keep = score, np.abs(r) <= 1.5
        for _ in range(3):  # refit on the hits that agree, then re-check agreement
            coef = np.polyfit(hits_t[keep], hits_d[keep], degree)
            resid = hits_d - np.polyval(coef, hits_t)
            keep = np.abs(resid) <= 1.5
        # border points only where good hits are close by
        gap = 1.5 * (ts[1] - ts[0])
        good_t = hits_t[keep]
        out_t = np.array([t for t in np.linspace(0.12, 0.88, 8) if np.abs(good_t - t).min() <= gap])
        d = np.polyval(coef, out_t)
        sides[name] = a + out_t[:, None] * (b - a) + d[:, None] * normal
        print(f'  {name} edge: {keep.sum()}/{n_rays} hits on the curve, fit error '
              f'{np.median(np.abs(resid[keep])):.2f} px, {len(out_t)}/8 border points placed')
    return sides


def write_border(path, corners, sides):
    """Save corners + side points in the format the editor loads."""
    lines = ['corners:'] + [f'  {nm}: {{x: {c[0]:.2f}, y: {c[1]:.2f}}}' for nm, c in zip(CORNER_NAMES, corners)]
    for name, _, _ in SIDES:
        lines.append(f'{name}:')
        lines += [f'  - {{x: {x:.2f}, y: {y:.2f}}}' for x, y in sides[name]]
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def read_border(path, n=1000):
    """Load corners + side points and return a dense, smooth closed outline (video pixels)."""
    with open(path) as f:
        d = yaml.safe_load(f)
    c = {k: (v['x'], v['y']) for k, v in d['corners'].items()}
    side = lambda name: [(p['x'], p['y']) for p in (d.get(name) or [])]
    ring = ([c['top_left']] + side('top') + [c['top_right']] + side('right') + [c['bottom_right']]
            + side('bottom') + [c['bottom_left']] + side('left'))
    closed = np.vstack([np.array(ring, dtype=np.float64), ring[:1]])
    # periodic spline through the points, parameterized by chord length
    t = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))])
    sx = CubicSpline(t, closed[:, 0], bc_type='periodic')
    sy = CubicSpline(t, closed[:, 1], bc_type='periodic')
    tt = np.linspace(0, t[-1], n, endpoint=False)
    return np.c_[sx(tt), sy(tt)]


def resample_closed(outline, n):
    """Evenly spaced points around a closed polygon."""
    pts = np.vstack([outline, outline[:1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])]


def outline_mask(outline, shape):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [outline.round().astype(np.int32)], 255)
    return mask


def inside_outline(outline, frame_shape, mx, my, ss=4):
    """Which output pixels (via lookup maps mx, my) land inside the outline, to sub-pixel precision.

    A mask at video resolution is a staircase of whole pixels. Where the video
    is squeezed (the side of the screen far from the camera) one video pixel
    covers several output pixels, and the staircase shows as a wobbly edge.
    So draw the mask at ss times the resolution and interpolate it.
    """
    h, w = frame_shape[:2]
    big = np.zeros((h * ss, w * ss), np.uint8)
    shift = 4  # fillPoly takes fixed-point vertices: 4 fractional bits
    pts = ((outline + 0.5) * ss - 0.5) * (1 << shift)
    cv2.fillPoly(big, [np.round(pts).astype(np.int32)], 255, lineType=cv2.LINE_AA, shift=shift)
    bx = ((mx + 0.5) * ss - 0.5).astype(np.float32)
    by = ((my + 0.5) * ss - 0.5).astype(np.float32)
    return cv2.remap(big, bx, by, cv2.INTER_LINEAR, borderValue=0) >= 128
