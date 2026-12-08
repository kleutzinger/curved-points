"""The warp from video pixels to the flat game picture, and its lookup table.

The model maps video pixels -> reference (game picture) pixels: radial
lens/CRT distortion (k1, k2, centre) followed by a homography. Stage 1 fits it
to character select feature matches. Stage 2 adds the screen border: the TV
hides a rectangular margin of the picture (overscan), so border points should
land on the sides of an axis-aligned rectangle in reference space.
"""
from importlib.resources import files

import cv2
import numpy as np
from scipy.interpolate import griddata
from scipy.optimize import least_squares

from .border import inside_outline, outline_mask, resample_closed

OUT_W, OUT_H = 876, 720  # Melee's true 73:60 display shape
REFERENCE = files(__package__) / 'data' / 'css_reference.png'


def load_reference(path=REFERENCE):
    """The clean character select screen, scaled to the 73:60 output size."""
    return cv2.resize(cv2.imread(str(path)), (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)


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


def fit_model(model, pr, pv, outline, frame_shape, border_weight=0.5):
    """Fit model params to matches (reference pr <- video pv) and the screen outline."""
    h, w = frame_shape[:2]
    H0, _ = cv2.findHomography(pv, pr, cv2.RANSAC, 15)
    x0 = np.concatenate([(H0 / H0[2, 2]).ravel()[:8], [0, 0, w / 2, h / 2]])

    # Stage 1: matches only, then drop outliers
    def r_match(p, a, b):
        return (model.apply(p, a) - b).ravel()

    f1 = least_squares(r_match, x0, args=(pv, pr), loss='soft_l1', f_scale=3, x_scale='jac')
    keep = np.hypot(*(model.apply(f1.x, pv) - pr).T) < 6
    pv, pr = pv[keep], pr[keep]
    f1 = least_squares(r_match, f1.x, args=(pv, pr), loss='soft_l1', f_scale=2, x_scale='jac')

    # Stage 2: border points should sit on the sides of a rectangle in reference space.
    # Assign each border point to a side once, skipping the rounded corners.
    bpts = resample_closed(outline, 400)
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

    p = least_squares(r_all, np.concatenate([f1.x, rect0]), loss='soft_l1', f_scale=3, x_scale='jac').x
    stats = {
        'matches': len(pv),
        'match_err_median': float(np.median(np.hypot(*(model.apply(p, pv) - pr).T))),
        'border_err_median': float(np.median(np.abs(r_all(p)[2 * len(pv):] / border_weight))),
    }
    return p, stats


def build_lut(model, p, outline, frame_shape, out_w=OUT_W, out_h=OUT_H):
    """Invert the model: for each output pixel, which video pixel to sample (-1 = black)."""
    mask = outline_mask(outline, frame_shape)
    ys, xs = np.nonzero(cv2.dilate(mask, np.ones((9, 9), np.uint8))[::2, ::2])
    vid = np.c_[xs * 2, ys * 2].astype(np.float64)
    ref = model.apply(p, vid)
    gx, gy = np.meshgrid(np.arange(out_w, dtype=np.float64), np.arange(out_h, dtype=np.float64))
    mx = np.nan_to_num(griddata(ref, vid[:, 0], (gx, gy), method='linear'), nan=-1).astype(np.float32)
    my = np.nan_to_num(griddata(ref, vid[:, 1], (gx, gy), method='linear'), nan=-1).astype(np.float32)
    inside = inside_outline(outline, frame_shape, mx, my)  # black out what's outside the visible screen
    mx[~inside] = -1
    my[~inside] = -1
    return mx, my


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

    Returns the trimmed maps, the rectangle (x0, x1, y0, y1) and the fraction
    of it that shows black notch.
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
