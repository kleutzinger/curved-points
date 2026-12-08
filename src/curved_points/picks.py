"""The human-picked setup: 4 screen corners and glare centers (setup.yaml)."""
import cv2
import numpy as np
import yaml

from . import CurvedPointsError
from .border import CORNER_NAMES, screen_region


def read_setup(path):
    """Screen corners (TL, TR, BR, BL) and glare centers picked in the editor."""
    with open(path) as f:
        d = yaml.safe_load(f) or {}
    c = d.get('corners') or {}
    if not all(n in c for n in CORNER_NAMES):
        raise CurvedPointsError(f'{path} needs all 4 corners')
    pts = np.array([[c[n]['x'], c[n]['y']] for n in CORNER_NAMES], dtype=np.float64)
    # the editor names corners by click order; sort them by position so any order works
    x, y = pts[:, 0], pts[:, 1]
    order = [np.argmin(x + y), np.argmax(x - y), np.argmax(x + y), np.argmin(x - y)]
    if len(set(order)) < 4:
        raise CurvedPointsError(f'{path}: corners should be 4 distinct screen corners')
    glares = [(g['x'], g['y']) for g in (d.get('glares') or [])]
    return pts[order], glares


def write_setup(path, corners, glares=()):
    """Save corners (TL, TR, BR, BL) + glare centers in the format the editor loads."""
    lines = ['corners:'] + [f'  {nm}: {{x: {c[0]:.2f}, y: {c[1]:.2f}}}' for nm, c in zip(CORNER_NAMES, corners)]
    lines += ['top:', 'right:', 'bottom:', 'left:', 'glares:']
    lines += [f'  - {{x: {x:.2f}, y: {y:.2f}}}' for x, y in glares]
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def _frames_across(video_path, n, start=0.05, end=0.95):
    cap = cv2.VideoCapture(video_path)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    for t in np.linspace(start, end, n) * dur:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if ok:
            yield f


def setup_frame(video_path, n=15):
    """Median of frames spread across the video: steady bezel and glare, no game motion."""
    return np.median(np.stack(list(_frames_across(video_path, n))), axis=0).astype(np.uint8)


def auto_corners(video_path, n=60):
    """Quick guess at the 4 screen corners (TL, TR, BR, BL) from ~n frames spread over the video.

    The screen is where the picture changes; its extreme points along the
    diagonals are the corners. Glare or static HUD at a corner makes that
    corner land too far inward, so these are meant to be checked and adjusted.
    """
    acc = acc2 = None
    k = 0
    for f in _frames_across(video_path, n, 0.02, 0.98):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        acc = g if acc is None else acc + g
        acc2 = g * g if acc2 is None else acc2 + g * g
        k += 1
    std = np.sqrt(np.maximum(acc2 / k - (acc / k) ** 2, 0))
    region, _ = screen_region(cv2.GaussianBlur(std, (0, 0), 2))
    cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea)).reshape(-1, 2).astype(np.float64)
    x, y = hull[:, 0], hull[:, 1]
    return hull[[np.argmin(x + y), np.argmax(x - y), np.argmax(x + y), np.argmin(x - y)]]
