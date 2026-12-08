"""Calibrate a CRT video against a clean Melee character select screen (CSS).

The camera is assumed to stay put for the whole video. The pipeline:

1. Auto-detect the CRT screen: the game picture changes constantly while the
   bezel doesn't, so per-pixel variation across sampled frames lights up the
   screen. Its convex hull is the visible-screen border.
2. Find CSS frames by matching SIFT features against the reference image, and
   pool matches from all of them.
3. Fit a model mapping video pixels -> reference pixels:
   radial lens/CRT distortion (k1, k2, centre) followed by a homography.
   Stage 1 uses only feature matches. Stage 2 adds the detected border: the TV
   hides a rectangular margin of the picture (overscan), so border points
   should land on the sides of an axis-aligned rectangle in reference space.
4. Invert the model into a dense lookup table (reference pixel -> video pixel)
   and save it, along with debug images.
"""
import os

import click
import cv2
import numpy as np
import yaml
from scipy.interpolate import CubicSpline, griddata
from scipy.ndimage import binary_fill_holes
from scipy.optimize import least_squares

OUT_W, OUT_H = 876, 720  # Melee's true 73:60 display shape


def detect_border(video_path, step_s=0.5):
    """Detect the visible CRT screen from per-pixel variation over time.

    Returns the screen outline (convex hull, in video pixels) and the mean frame.
    """
    cap = cv2.VideoCapture(video_path)
    step = max(1, int(round(cap.get(cv2.CAP_PROP_FPS) * step_s)))
    acc = acc2 = acc_c = None
    n = i = 0
    while cap.grab():
        if i % step == 0:
            _, f = cap.retrieve()
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
            acc = g if acc is None else acc + g
            acc2 = g * g if acc2 is None else acc2 + g * g
            acc_c = f.astype(np.float32) if acc_c is None else acc_c + f
            n += 1
        i += 1
    std = np.sqrt(np.maximum(acc2 / n - (acc / n) ** 2, 0))
    s8 = cv2.normalize(cv2.GaussianBlur(std, (0, 0), 3), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, m = cv2.threshold(s8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    filled = binary_fill_holes(lab == biggest).astype(np.uint8) * 255
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    # The screen is convex: the hull removes notches from glare and static HUD
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    return hull.reshape(-1, 2).astype(np.float64), (acc_c / n).astype(np.uint8)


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


def find_css_matches(video_path, matcher, step_s=0.5, min_inliers=60):
    """Scan the video and pool matches from every frame that looks like the CSS."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, int(round(fps * step_s)))
    PR, PV, hits = [], [], []
    i = 0
    while cap.grab():
        if i % step == 0:
            _, f = cap.retrieve()
            pr, pv = matcher.match(f)
            if len(pr) >= min_inliers:
                PR.append(pr)
                PV.append(pv)
                hits.append((i / fps, len(pr), f))
        i += 1
    return PR, PV, hits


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


def build_lut(model, p, mask, out_w, out_h):
    """Invert the model: for each output (reference) pixel, which video pixel to sample."""
    ys, xs = np.nonzero(cv2.dilate(mask, np.ones((9, 9), np.uint8))[::2, ::2])
    vid = np.c_[xs * 2, ys * 2].astype(np.float64)
    ref = model.apply(p, vid)
    gx, gy = np.meshgrid(np.arange(out_w, dtype=np.float64), np.arange(out_h, dtype=np.float64))
    mx = griddata(ref, vid[:, 0], (gx, gy), method='linear')
    my = griddata(ref, vid[:, 1], (gx, gy), method='linear')
    mx = np.nan_to_num(mx, nan=-1).astype(np.float32)
    my = np.nan_to_num(my, nan=-1).astype(np.float32)
    # Black out anything that falls outside the visible screen
    inside = cv2.remap(mask, mx, my, cv2.INTER_NEAREST, borderValue=0) > 0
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


def clean_edges(mx, my, radius):
    """Trim the output to the largest rounded rectangle inside the visible area.

    Starts from the bounding box and moves in whichever sides still poke
    outside the visible picture, so each side gives up as little as possible.
    """
    inside = mx >= 0
    ys, xs = np.nonzero(inside)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    while True:
        rr = rounded_rect_mask(inside.shape, x0, x1, y0, y1, radius)
        vy, vx = np.nonzero(rr & ~inside)
        if len(vx) == 0:
            break
        # blame each bad pixel on the side it is closest to
        d = np.c_[vx - x0, x1 - vx, vy - y0, y1 - vy]
        hit = np.bincount(np.argmin(d, axis=1), minlength=4) > 0
        x0, x1, y0, y1 = x0 + hit[0], x1 - hit[1], y0 + hit[2], y1 - hit[3]
    mx, my = mx.copy(), my.copy()
    mx[~rr] = -1
    my[~rr] = -1
    return mx, my, (int(x0), int(x1), int(y0), int(y1))


@click.command()
@click.option('--video', default='vids/VID_20261107_160722.mp4', help='CRT video to calibrate.')
@click.option('--reference', default='vids/css_reference.png', help='Clean character select screen.')
@click.option('--out', default='vids/calibration.npz', help='Where to save the lookup table.')
@click.option('--debug-dir', default='vids/debug', help='Where to write debug images.')
@click.option('--border', default='vids/border.yaml',
              help='Screen border (corners + edge points). Auto-detected if missing; edit it in main.lua.')
@click.option('--redetect', is_flag=True, help='Overwrite --border with a fresh auto-detection.')
@click.option('--corner-radius', default=72, show_default=True,
              help='Corner radius (output px) of the clean rounded-rectangle edge.')
@click.option('--exact-edge', is_flag=True,
              help="Keep the bezel's exact (wavy) edge instead of trimming to a clean rounded rectangle.")
def main(video, reference, out, debug_dir, border, redetect, corner_radius, exact_edge):
    os.makedirs(debug_dir, exist_ok=True)

    # Step 1: propose a border and stop so a human can check it
    if redetect or not os.path.exists(border):
        print('detecting screen border...')
        hull, mean = detect_border(video)
        write_border_yaml(hull, border)
        frame_path = os.path.join(os.path.dirname(border) or '.', 'border_frame.png')
        cv2.imwrite(frame_path, mean)
        print(f'\nwrote {border}. Check it, drag any points glare pulled inward onto the real edge, click Export:')
        print(f'  love . {frame_path} {border}')
        print('then run this again to fit.')
        return

    # Step 2: fit using the (possibly hand-corrected) border
    ref = cv2.resize(cv2.imread(reference), (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)
    outline = read_border_yaml(border)
    print(f'using border from {border}')

    print('finding character select frames...')
    PR, PV, hits = find_css_matches(video, Matcher(ref))
    if not hits:
        raise click.ClickException('no character select frames found')
    print(f'  {len(hits)} frames at ' + ', '.join(f'{t:.1f}s' for t, _, _ in hits))
    pr, pv = np.vstack(PR), np.vstack(PV)
    best = max(hits, key=lambda x: x[1])[2]

    print('fitting...')
    model = Model(best.shape)
    p, stats = fit_model(model, pr, pv, outline, best.shape)
    for k, v in stats.items():
        print(f'  {k}: {v:.2f}' if isinstance(v, float) else f'  {k}: {v}')
    print(f'  visible area in output px: x {p[12]:.0f}..{p[13]:.0f}, y {p[14]:.0f}..{p[15]:.0f}')

    mx, my = build_lut(model, p, outline_mask(outline, best.shape), OUT_W, OUT_H)
    if not exact_edge:
        before = (mx >= 0).sum()
        mx, my, (x0, x1, y0, y1) = clean_edges(mx, my, corner_radius)
        print(f'  clean edge: x {x0}..{x1}, y {y0}..{y1}, radius {corner_radius} '
              f'(trims {100 * (1 - (mx >= 0).sum() / before):.1f}% of visible pixels)')
    np.savez_compressed(out, map_x=mx, map_y=my, params=p)
    print(f'saved {out}')

    # Verification images
    dbg = best.copy()
    cv2.polylines(dbg, [outline.round().astype(np.int32)], True, (0, 255, 0), 2)
    cv2.imwrite(f'{debug_dir}/border.png', dbg)
    warped = cv2.remap(best, mx, my, cv2.INTER_LINEAR, borderValue=0)
    cv2.imwrite(f'{debug_dir}/css_unwarped.png', warped)
    cv2.imwrite(f'{debug_dir}/css_vs_reference.png', cv2.addWeighted(warped, 0.5, ref, 0.5, 0))
    cap = cv2.VideoCapture(video)
    for t in (30, 60, 140, 200):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if ok:
            cv2.imwrite(f'{debug_dir}/gameplay_{t}s.png', cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderValue=0))
    print(f'verification images in {debug_dir}/')


if __name__ == '__main__':
    main()
