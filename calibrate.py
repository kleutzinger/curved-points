"""Calibrate a CRT video against a clean Melee character select screen (CSS).

The camera is assumed to stay put for the whole video. The pipeline:

0. Setup (first run): a human picks the 4 screen corners and the center of
   each glare in main.lua, saved as vids/setup.yaml.
1. One pass over the video, inside the screen only: per-pixel variation (the
   game picture changes while the bezel doesn't, so this lights up the
   screen), character select (CSS) matches against the reference image, and
   crops around each glare. The result is cached.
2. Border: the varying region's convex hull plus the picked corners, saved as
   vids/border.yaml (used as-is if it already exists, e.g. hand-edited).
   Glare: fitted by deglare.py and saved as vids/glare.npz.
3. Fit a model mapping video pixels -> reference pixels:
   radial lens/CRT distortion (k1, k2, centre) followed by a homography.
   Stage 1 uses only feature matches. Stage 2 adds the detected border: the TV
   hides a rectangular margin of the picture (overscan), so border points
   should land on the sides of an axis-aligned rectangle in reference space.
4. Invert the model into a dense lookup table (reference pixel -> video pixel)
   and save it, along with debug images.
"""
import glob
import hashlib
import os

import click
import cv2
import numpy as np
import yaml
from scipy.interpolate import CubicSpline, griddata
from scipy.ndimage import binary_fill_holes
from scipy.optimize import least_squares

import deglare

OUT_W, OUT_H = 876, 720  # Melee's true 73:60 display shape


def read_setup(path):
    """Screen corners (TL, TR, BR, BL) and glare centers picked in main.lua."""
    with open(path) as f:
        d = yaml.safe_load(f) or {}
    c = d.get('corners') or {}
    names = ['top_left', 'top_right', 'bottom_right', 'bottom_left']
    if not all(n in c for n in names):
        raise click.ClickException(f'{path} needs all 4 corners')
    pts = np.array([[c[n]['x'], c[n]['y']] for n in names], dtype=np.float64)
    # main.lua names corners by click order; sort them by position so any order works
    x, y = pts[:, 0], pts[:, 1]
    order = [np.argmin(x + y), np.argmax(x - y), np.argmax(x + y), np.argmin(x - y)]
    if len(set(order)) < 4:
        raise click.ClickException(f'{path}: corners should be 4 distinct screen corners')
    corners = pts[order]
    glares = [(g['x'], g['y']) for g in (d.get('glares') or [])]
    return corners, glares


def setup_frame(video_path, n=15):
    """Median of frames spread across the video: steady bezel and glare, no game motion."""
    cap = cv2.VideoCapture(video_path)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    frames = []
    for t in np.linspace(0.05, 0.95, n) * dur:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if ok:
            frames.append(f)
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def auto_corners(video_path, n=60):
    """Quick guess at the 4 screen corners (TL, TR, BR, BL) from ~n frames spread over the video.

    The screen is where the picture changes; its extreme points along the
    diagonals are the corners. Glare or static HUD at a corner makes that
    corner land too far inward, so these are meant to be checked and adjusted.
    """
    cap = cv2.VideoCapture(video_path)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    acc = acc2 = None
    k = 0
    for t in np.linspace(0.02, 0.98, n) * dur:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        acc = g if acc is None else acc + g
        acc2 = g * g if acc2 is None else acc2 + g * g
        k += 1
    std = np.sqrt(np.maximum(acc2 / k - (acc / k) ** 2, 0))
    region, _ = _screen_region(cv2.GaussianBlur(std, (0, 0), 2))
    cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea)).reshape(-1, 2).astype(np.float64)
    x, y = hull[:, 0], hull[:, 1]
    return hull[[np.argmin(x + y), np.argmax(x - y), np.argmax(x + y), np.argmin(x - y)]]


def write_setup(path, corners, glares=()):
    """Save corners (TL, TR, BR, BL) + glare centers in the format main.lua loads."""
    names = ['top_left', 'top_right', 'bottom_right', 'bottom_left']
    lines = ['corners:'] + [f'  {nm}: {{x: {c[0]:.2f}, y: {c[1]:.2f}}}' for nm, c in zip(names, corners)]
    lines += ['top:', 'right:', 'bottom:', 'left:', 'glares:']
    lines += [f'  - {{x: {x:.2f}, y: {y:.2f}}}' for x, y in glares]
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def scan_video(video_path, box, matcher, glare_boxes, step_s=0.5, min_inliers=60):
    """One pass over the video, looking only inside the screen box.

    Collects per-pixel variation (for the border), character select matches,
    and small crops around each picked glare.
    """
    x0, y0, x1, y1 = box
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, int(round(fps * step_s)))
    acc = acc2 = None
    n = i = 0
    PR, PV, hit_times, hit_frames = [], [], [], []
    crops = [[] for _ in glare_boxes]
    frame_idx = []
    while cap.grab():
        if i % step == 0:
            _, f = cap.retrieve()
            c = f[y0:y1, x0:x1]
            g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32)
            acc = g if acc is None else acc + g
            acc2 = g * g if acc2 is None else acc2 + g * g
            n += 1
            pr, pv = matcher.match(c)
            if len(pr) >= min_inliers:
                PR.append(pr)
                PV.append(pv + [x0, y0])
                hit_times.append(i / fps)
                hit_frames.append(f.copy() if len(hit_frames) < 300 else None)
            for k, (gx0, gy0, gx1, gy1) in enumerate(glare_boxes):
                crops[k].append(f[gy0:gy1, gx0:gx1].copy())
            frame_idx.append(i)
        i += 1
    std = np.sqrt(np.maximum(acc2 / n - (acc / n) ** 2, 0))
    return {'std': std, 'PR': PR, 'PV': PV, 'hit_times': hit_times, 'hit_frames': hit_frames,
            'crops': crops, 'frame_idx': np.array(frame_idx), 'fps': fps}


def consistent_css_frames(PR, PV, tol=0.15):
    """Indices of candidate frames that really are the character select screen.

    A loose match count lets some gameplay frames through. Each real CSS frame
    maps the reference onto the screen the same way (the camera doesn't move),
    so fit a homography per frame, drop degenerate ones, and keep the frames
    whose mapping agrees with the majority to within tol times the screen's
    size in the video. (A homography can't follow lens curvature, so real
    frames still differ by a few percent at the edges; false ones by far more.)
    """
    gx, gy = np.meshgrid(np.linspace(60, 816, 5), np.linspace(60, 660, 4))
    probe = np.c_[gx.ravel(), gy.ravel()].reshape(-1, 1, 2)
    maps = {}
    for k, (pr, pv) in enumerate(zip(PR, PV)):
        H, inl = cv2.findHomography(pr, pv, cv2.RANSAC, 5)
        if H is None or inl.sum() < 30:
            continue
        q = cv2.perspectiveTransform(probe, H).reshape(-1, 2)
        if not np.isfinite(q).all() or cv2.contourArea(cv2.convexHull(q.astype(np.float32))) < 100 * 100:
            continue  # collapsed or exploded: not a real view of the screen
        maps[k] = q
    if not maps:
        return []
    med = np.median(np.stack(list(maps.values())), axis=0)
    limit = tol * np.sqrt(cv2.contourArea(cv2.convexHull(med.astype(np.float32))))
    return [k for k, q in maps.items() if np.abs(q - med).max() <= limit]


SIDES = (('top', 0, 1), ('right', 1, 2), ('bottom', 2, 3), ('left', 3, 0))  # corner index pairs, main.lua order


def _screen_region(sm):
    """Rough screen area: the largest high-variation region, holes filled."""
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
    is where per-pixel variation is high. For each side, between its two picked
    corners, short lines are cast across the edge. Each first finds roughly
    where it enters the screen area (from far outside, so strongly bulging
    edges are found), then the exact sub-pixel point where the variation
    crosses the screen/bezel threshold near there. A low-order curve is fitted
    to the outer envelope of those hits: glare and static dark patches only
    push hits inward, so hits well inside the curve are ignored, and no border
    points are placed where there are no good hits nearby (e.g. under glare).

    Returns {side: points along the side, ordered as main.lua expects}.
    """
    sm = cv2.GaussianBlur(std.astype(np.float32), (0, 0), 2)
    region, thr = _screen_region(sm)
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
            raise click.ClickException(f'could not find the {name} edge of the screen; edit the border by hand')
        # The true edge is the outermost smooth curve through most hits. Glare and
        # static HUD only push hits inward. RANSAC: try curves through random hit
        # subsets, score by hits on the curve minus a penalty for hits outside it.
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
        out_t = np.linspace(0.12, 0.88, 8)
        gap = 1.5 * (ts[1] - ts[0])
        good_t = hits_t[keep]
        out_t = np.array([t for t in out_t if np.abs(good_t - t).min() <= gap])
        d = np.polyval(coef, out_t)
        sides[name] = a + out_t[:, None] * (b - a) + d[:, None] * normal
        print(f'  {name} edge: {keep.sum()}/{n_rays} hits on the curve, fit error '
              f'{np.median(np.abs(resid[keep])):.2f} px, {len(out_t)}/8 border points placed')
    return sides


def write_border_points(path, corners, sides):
    """Save picked corners + fitted side points in the format main.lua loads."""
    names = ['top_left', 'top_right', 'bottom_right', 'bottom_left']
    lines = ['corners:'] + [f'  {nm}: {{x: {c[0]:.2f}, y: {c[1]:.2f}}}' for nm, c in zip(names, corners)]
    for name, _, _ in SIDES:
        lines.append(f'{name}:')
        lines += [f'  - {{x: {x:.2f}, y: {y:.2f}}}' for x, y in sides[name]]
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def write_border_yaml(outline, path, per_edge=6):
    """Save an outline as corners + edge points, in the format main.lua loads.

    Corners are the outline's extreme points along the diagonals. Edge order
    matches main.lua's sortPoints: top L->R, right T->B, bottom R->L, left B->T.
    """
    pts = hull_resample(outline, 800)
    # clockwise on screen (y down) means positive shoelace area
    if np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]) < 0:
        pts = pts[::-1]
    x, y = pts[:, 0], pts[:, 1]
    idx = [np.argmin(x + y), np.argmax(x - y), np.argmax(x + y), np.argmin(x - y)]  # TL TR BR BL
    names = ['top_left', 'top_right', 'bottom_right', 'bottom_left']
    lines = ['corners:'] + [f'  {nm}: {{x: {pts[i, 0]:.2f}, y: {pts[i, 1]:.2f}}}' for nm, i in zip(names, idx)]
    for k, edge in enumerate(['top', 'right', 'bottom', 'left']):
        a, b = idx[k], idx[(k + 1) % 4]
        arc = np.roll(pts, -a, axis=0)[:(b - a) % len(pts) + 1]
        lines.append(f'{edge}:')
        for j in np.linspace(0, len(arc) - 1, per_edge + 2)[1:-1].round().astype(int):
            lines.append(f'  - {{x: {arc[j, 0]:.2f}, y: {arc[j, 1]:.2f}}}')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def read_border_yaml(path):
    """Load corners + edge points and return a dense closed outline (video pixels)."""
    with open(path) as f:
        d = yaml.safe_load(f)
    c = {k: (v['x'], v['y']) for k, v in d['corners'].items()}
    edge = lambda name: [(p['x'], p['y']) for p in (d.get(name) or [])]
    ring = ([c['top_left']] + edge('top') + [c['top_right']] + edge('right') + [c['bottom_right']]
            + edge('bottom') + [c['bottom_left']] + edge('left'))
    ring = np.array(ring, dtype=np.float64)
    # smooth closed curve through the points, parameterized by chord length
    closed = np.vstack([ring, ring[:1]])
    t = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))])
    sx = CubicSpline(t, closed[:, 0], bc_type='periodic')
    sy = CubicSpline(t, closed[:, 1], bc_type='periodic')
    tt = np.linspace(0, t[-1], 1000, endpoint=False)
    return np.c_[sx(tt), sy(tt)]


def outline_mask(outline, shape):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [outline.round().astype(np.int32)], 255)
    return mask


class Matcher:
    def __init__(self, ref):
        self.sift = cv2.SIFT_create(nfeatures=8000)
        self.k, self.d = self.sift.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), None)
        self.bf = cv2.BFMatcher()

    def match(self, frame):
        """Return (ref_pts, video_pts) that agree with a loose homography."""
        g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        k, d = self.sift.detectAndCompute(g, None)
        if d is None or len(k) < 10:
            return np.empty((0, 2)), np.empty((0, 2))
        good = [a for a, b in self.bf.knnMatch(self.d, d, k=2) if a.distance < 0.8 * b.distance]
        if len(good) < 10:
            return np.empty((0, 2)), np.empty((0, 2))
        pr = np.float64([self.k[a.queryIdx].pt for a in good])
        pv = np.float64([k[a.trainIdx].pt for a in good])
        _, inl = cv2.findHomography(pr, pv, cv2.RANSAC, 15)
        if inl is None:
            return np.empty((0, 2)), np.empty((0, 2))
        inl = inl.ravel().astype(bool)
        return pr[inl], pv[inl]


class Model:
    """video pixel -> reference pixel: radial distortion, then homography."""

    def __init__(self, frame_shape):
        h, w = frame_shape[:2]
        self.scale = float(max(w, h))

    def apply(self, p, pts):
        k1, k2, cx, cy = p[8:12]
        c = np.array([cx, cy])
        d = (pts - c) / self.scale
        r2 = (d ** 2).sum(1, keepdims=True)
        und = c + d * self.scale * (1 + k1 * r2 + k2 * r2 ** 2)
        H = np.append(p[:8], 1).reshape(3, 3)
        return cv2.perspectiveTransform(und.reshape(-1, 1, 2), H).reshape(-1, 2)


def fit_model(model, pr, pv, hull, frame_shape, border_weight=0.5):
    h, w = frame_shape[:2]
    H0, _ = cv2.findHomography(pv, pr, cv2.RANSAC, 15)
    x0 = np.concatenate([(H0 / H0[2, 2]).ravel()[:8], [0, 0, w / 2, h / 2]])

    # Stage 1: matches only, then drop outliers
    def r_match(p, a, b):
        return (model.apply(p, a) - b).ravel()

    f1 = least_squares(r_match, x0, args=(pv, pr), loss='soft_l1', f_scale=3, x_scale='jac')
    err = np.hypot(*(model.apply(f1.x, pv) - pr).T)
    keep = err < 6
    pv, pr = pv[keep], pr[keep]
    f1 = least_squares(r_match, f1.x, args=(pv, pr), loss='soft_l1', f_scale=2, x_scale='jac')

    # Stage 2: border points should sit on the sides of a rectangle in reference space.
    # Assign each border point to a side once, skipping the rounded corners.
    bpts = hull_resample(hull, 400)
    br = model.apply(f1.x, bpts)
    x_lo, x_hi = np.percentile(br[:, 0], [5, 95])
    y_lo, y_hi = np.percentile(br[:, 1], [5, 95])
    rect0 = np.array([x_lo, x_hi, y_lo, y_hi])
    side = np.argmin(np.abs(np.c_[br[:, 0] - x_lo, br[:, 0] - x_hi, br[:, 1] - y_lo, br[:, 1] - y_hi]), axis=1)
    # distance along the side from its ends, as a fraction; drop the outer 15%
    along = np.where(side < 2, (br[:, 1] - y_lo) / (y_hi - y_lo), (br[:, 0] - x_lo) / (x_hi - x_lo))
    use = (along > 0.15) & (along < 0.85)
    bpts, side = bpts[use], side[use]
    axis = np.where(side < 2, 0, 1)

    def r_all(p):
        rm = (model.apply(p, pv) - pr).ravel()
        q = model.apply(p, bpts)
        rb = q[np.arange(len(q)), axis] - p[12 + side]
        return np.concatenate([rm, border_weight * rb])

    f2 = least_squares(r_all, np.concatenate([f1.x, rect0]), loss='soft_l1', f_scale=3, x_scale='jac')
    p = f2.x
    stats = {
        'matches': len(pv),
        'match_err_median': float(np.median(np.hypot(*(model.apply(p, pv) - pr).T))),
        'border_err_median': float(np.median(np.abs(r_all(p)[2 * len(pv):] / border_weight))),
        'stage1_match_err_median': float(np.median(np.hypot(*(model.apply(f1.x, pv) - pr).T))),
    }
    return p, stats


def hull_resample(hull, n):
    """Evenly spaced points around a closed polygon."""
    pts = np.vstack([hull, hull[:1]])
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])]


def build_lut(model, p, outline, frame_shape, out_w, out_h):
    """Invert the model: for each output (reference) pixel, which video pixel to sample."""
    mask = outline_mask(outline, frame_shape)
    ys, xs = np.nonzero(cv2.dilate(mask, np.ones((9, 9), np.uint8))[::2, ::2])
    vid = np.c_[xs * 2, ys * 2].astype(np.float64)
    ref = model.apply(p, vid)
    gx, gy = np.meshgrid(np.arange(out_w, dtype=np.float64), np.arange(out_h, dtype=np.float64))
    mx = griddata(ref, vid[:, 0], (gx, gy), method='linear')
    my = griddata(ref, vid[:, 1], (gx, gy), method='linear')
    mx = np.nan_to_num(mx, nan=-1).astype(np.float32)
    my = np.nan_to_num(my, nan=-1).astype(np.float32)
    # Black out anything that falls outside the visible screen
    inside = inside_outline(outline, frame_shape, mx, my)
    mx[~inside] = -1
    my[~inside] = -1
    return mx, my


def inside_outline(outline, frame_shape, mx, my, ss=4):
    """Which output pixels land inside the outline, to sub-pixel precision.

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


def rounded_rect_mask(shape, x0, x1, y0, y1, r):
    mask = np.zeros(shape, np.uint8)
    r = int(max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2)))
    cv2.rectangle(mask, (x0 + r, y0), (x1 - r, y1), 255, -1)
    cv2.rectangle(mask, (x0, y0 + r), (x1, y1 - r), 255, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(mask, (cx, cy), r, 255, -1)
    return mask > 0


def clean_edges(mx, my, radius, notch=0.0):
    """Trim the output to a rounded rectangle.

    notch = 0: the largest rounded rectangle fully inside the visible area.
    Each side moves in until nothing it encloses is outside the picture.

    notch > 0: each side is placed so that only that fraction of its length is
    cut by the TV's edge. Where the TV hides more (e.g. one corner), a small
    black notch shows instead of the whole side moving in.
    """
    inside = mx >= 0
    ys, xs = np.nonzero(inside)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    if notch <= 0:
        while True:
            rr = rounded_rect_mask(inside.shape, x0, x1, y0, y1, radius)
            vy, vx = np.nonzero(rr & ~inside)
            if len(vx) == 0:
                break
            # blame each bad pixel on the side it is closest to
            d = np.c_[vx - x0, x1 - vx, vy - y0, y1 - vy]
            hit = np.bincount(np.argmin(d, axis=1), minlength=4) > 0
            x0, x1, y0, y1 = x0 + hit[0], x1 - hit[1], y0 + hit[2], y1 - hit[3]
    else:
        q = 100 * notch
        for _ in range(3):  # sides depend on each other's extent; settles quickly
            r = int(min(radius, (x1 - x0) // 2, (y1 - y0) // 2))
            rows = inside[y0 + r:y1 - r + 1]
            cols = inside[:, x0 + r:x1 - r + 1]
            rows, cols = rows[rows.any(1)], cols[:, cols.any(0)]
            left = np.argmax(rows, axis=1)
            right = inside.shape[1] - 1 - np.argmax(rows[:, ::-1], axis=1)
            top = np.argmax(cols, axis=0)
            bottom = inside.shape[0] - 1 - np.argmax(cols[::-1], axis=0)
            x0, x1 = int(np.percentile(left, 100 - q)), int(np.percentile(right, q))
            y0, y1 = int(np.percentile(top, 100 - q)), int(np.percentile(bottom, q))
        rr = rounded_rect_mask(inside.shape, x0, x1, y0, y1, radius)
    mx, my = mx.copy(), my.copy()
    keep = rr & inside
    mx[~keep] = -1
    my[~keep] = -1
    return mx, my, (int(x0), int(x1), int(y0), int(y1)), float((rr & ~inside).sum() / rr.sum())


def _cache_key(paths, *values):
    """Changes when anything the video scan depends on changes."""
    h = hashlib.sha1()
    for path in paths:
        st = os.stat(path)
        h.update(f'{path}:{st.st_size}:{st.st_mtime_ns}'.encode())
    h.update(repr(values).encode())
    return h.hexdigest()


def scan_params(video, reference, setup):
    """What the video scan depends on: screen box, glare boxes and the cache key."""
    corners, glares = read_setup(setup)
    cap = cv2.VideoCapture(video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    margin = 60  # screen edges bulge out past the corners; rounding to 20 px keeps small
    #              corner adjustments from invalidating the cache
    x0, y0 = np.maximum((corners.min(0) - margin) // 20 * 20, 0).astype(int)
    x1, y1 = np.minimum(-((-(corners.max(0) + margin)) // 20) * 20, [W, H]).astype(int)
    box = (int(x0), int(y0), int(x1), int(y1))
    gboxes = deglare.glare_boxes(glares, (H, W))
    key = _cache_key([video, reference], box, [(round(x, 1), round(y, 1)) for x, y in glares],
                     'scan-v3')  # bump when the scan's results change meaning
    return corners, glares, box, gboxes, key


def scan_is_current(video, reference, setup, cache):
    if not (os.path.exists(setup) and os.path.exists(cache)):
        return False
    try:
        return str(np.load(cache)['key']) == scan_params(video, reference, setup)[4]
    except (click.ClickException, KeyError, OSError):
        return False


def scan_step(video, reference, setup, cache, glare_out, force=False):
    """One pass over the video (cached). Also fits glare if any were picked."""
    corners, glares, box, gboxes, key = scan_params(video, reference, setup)
    print(f'setup: {len(glares)} glare(s) to remove')
    if not force and os.path.exists(cache) and str(np.load(cache)['key']) == key:
        print('using cached video scan')
        c = np.load(cache)
        std, best, pr, pv, hit_times = c['std'], c['best'], c['pr'], c['pv'], c['hit_times']
    else:
        print('scanning video (a few minutes)...')
        ref = cv2.resize(cv2.imread(reference), (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
        sc = scan_video(video, box, Matcher(ref), gboxes)
        if not sc['PR']:
            raise click.ClickException('no character select frames found in the video')
        good = consistent_css_frames(sc['PR'], sc['PV'])
        dropped = [t for k, t in enumerate(sc['hit_times']) if k not in good]
        if dropped:
            print('  ignoring false character select matches at ' + ', '.join(f'{t:.1f}s' for t in dropped))
        if not good:
            raise click.ClickException('no consistent character select frames found in the video')
        std, hit_times = sc['std'], np.array([sc['hit_times'][k] for k in good])
        pr, pv = np.vstack([sc['PR'][k] for k in good]), np.vstack([sc['PV'][k] for k in good])
        best = sc['hit_frames'][max((k for k in good if sc['hit_frames'][k] is not None),
                                    key=lambda k: len(sc['PR'][k]))]
        gm = None
        if glares:
            print('fitting glare...')
            gm = deglare.fit(sc['crops'], gboxes, glares, sc['frame_idx'], sc['fps'])
            if gm is not None:
                np.savez_compressed(glare_out, **gm)
                print(f'  saved {glare_out}')
        if gm is None and os.path.exists(glare_out):
            os.remove(glare_out)
        del sc
        np.savez_compressed(cache, key=key, std=std, best=best, pr=pr, pv=pv, hit_times=hit_times)
    print('  character select at ' + ', '.join(f'{t:.1f}s' for t in hit_times))
    return {'corners': corners, 'glares': glares, 'box': box, 'std': std, 'best': best,
            'pr': pr, 'pv': pv, 'hit_times': hit_times}


def border_step(scan, border, redetect=False):
    """Auto-detect the border unless border.yaml exists (e.g. hand-edited)."""
    if redetect or not os.path.exists(border):
        write_border_points(border, scan['corners'], fit_border(scan['std'], scan['box'], scan['corners']))
        print(f'wrote auto-detected border to {border}')
    else:
        print(f'using border from {border}')
    return read_border_yaml(border)


def preview_times(video, n=4):
    """Times spread through the video for preview frames."""
    cap = cv2.VideoCapture(video)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    return [round(dur * f) for f in np.linspace(0.15, 0.85, n)]


def fit_step(video, reference, scan, outline, out, debug_dir, glare_out,
             notch=0.25, corner_radius=72, exact_edge=False):
    """Fit the warp, save the lookup table and write verification images. Returns image paths."""
    os.makedirs(debug_dir, exist_ok=True)
    best = scan['best']
    print('fitting...')
    model = Model(best.shape)
    p, stats = fit_model(model, scan['pr'], scan['pv'], outline, best.shape)
    for k, v in stats.items():
        print(f'  {k}: {v:.2f}' if isinstance(v, float) else f'  {k}: {v}')
    print(f'  visible area in output px: x {p[12]:.0f}..{p[13]:.0f}, y {p[14]:.0f}..{p[15]:.0f}')

    mx, my = build_lut(model, p, outline, best.shape, OUT_W, OUT_H)
    if not exact_edge:
        before = (mx >= 0).sum()
        mx, my, (x0, x1, y0, y1), black = clean_edges(mx, my, corner_radius, notch)
        print(f'  clean edge: x {x0}..{x1}, y {y0}..{y1}, radius {corner_radius}, notch {notch} '
              f'(trims {100 * (1 - (mx >= 0).sum() / before):.1f}% of visible pixels, '
              f'{100 * black:.1f}% of the frame shows black notch)')
    np.savez_compressed(out, map_x=mx, map_y=my, params=p)
    print(f'saved {out}')

    # Verification images
    for old in glob.glob(f'{debug_dir}/gameplay_*.png'):
        os.remove(old)
    paths = []
    dbg = best.copy()
    cv2.polylines(dbg, [outline.round().astype(np.int32)], True, (0, 255, 0), 2)
    for x, y in scan['corners']:
        cv2.circle(dbg, (int(x), int(y)), 6, (0, 0, 255), -1)
    for x, y in scan['glares']:
        cv2.drawMarker(dbg, (int(x), int(y)), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 14, 2)
    paths.append(f'{debug_dir}/border.png')
    cv2.imwrite(paths[-1], dbg)
    ref = cv2.resize(cv2.imread(reference), (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
    warped = cv2.remap(best, mx, my, cv2.INTER_LINEAR, borderValue=0)
    paths.append(f'{debug_dir}/css_vs_reference.png')
    cv2.imwrite(paths[-1], cv2.addWeighted(warped, 0.5, ref, 0.5, 0))
    dg = deglare.Deglarer(glare_out) if os.path.exists(glare_out) else None
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    for t in preview_times(video):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            continue
        img = cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderValue=0)
        if dg is not None:
            img = np.hstack([img, cv2.remap(dg.apply(f, int(round(t * fps))), mx, my, cv2.INTER_LINEAR, borderValue=0)])
        paths.append(f'{debug_dir}/gameplay_{t}s.png')
        cv2.imwrite(paths[-1], img)
    print(f'verification images in {debug_dir}/' + (' (gameplay: without | with glare removal)' if dg else ''))
    return paths


@click.command()
@click.option('--video', default='vids/VID_20261107_160722.mp4', help='CRT video to calibrate.')
@click.option('--reference', default='vids/css_reference.png', help='Clean character select screen.')
@click.option('--setup', default='vids/setup.yaml', help='Corners + glare centers picked in main.lua.')
@click.option('--border', default='vids/border.yaml',
              help='Screen border (corners + edge points). Auto-detected if missing; edit it in main.lua.')
@click.option('--redetect', is_flag=True, help='Overwrite --border with a fresh auto-detection.')
@click.option('--out', default='vids/calibration.npz', help='Where to save the lookup table.')
@click.option('--glare-out', default='vids/glare.npz', help='Where to save the glare model.')
@click.option('--debug-dir', default='vids/debug', help='Where to write debug images.')
@click.option('--notch', default=0.25, show_default=True,
              help='Fraction of each edge allowed to show black where the TV hides the picture, '
                   'instead of cutting that whole side in. 0 = never show black.')
@click.option('--corner-radius', default=72, show_default=True,
              help='Corner radius (output px) of the clean rounded-rectangle edge.')
@click.option('--exact-edge', is_flag=True,
              help="Keep the bezel's exact (wavy) edge instead of trimming to a clean rounded rectangle.")
def main(video, reference, setup, border, redetect, out, glare_out, debug_dir, notch, corner_radius, exact_edge):
    """Single-command version of the steps run.py offers interactively."""
    vdir = os.path.dirname(setup) or '.'
    if not os.path.exists(setup):
        frame_path = os.path.join(vdir, 'setup_frame.png')
        cv2.imwrite(frame_path, setup_frame(video))
        print(f'Pick the 4 screen corners (Corners) and the center of each glare to remove (Glares, can be none),')
        print(f'then click Export:\n  love . {frame_path} {setup}\nthen run this again.')
        return
    scan = scan_step(video, reference, setup, os.path.join(vdir, 'scan_cache.npz'), glare_out)
    outline = border_step(scan, border, redetect)
    fit_step(video, reference, scan, outline, out, debug_dir, glare_out, notch, corner_radius, exact_edge)


if __name__ == '__main__':
    main()
