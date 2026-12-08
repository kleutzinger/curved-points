"""The one slow pass over a video, and character select (CSS) matching.

Looking only inside the screen (from the picked corners), the pass collects:
per-pixel variation (the game picture changes while the bezel doesn't, which
finds the border), feature matches against the clean CSS reference, and small
crops around each picked glare. Results are cached per video.
"""
import hashlib
import os

import cv2
import numpy as np

from . import CurvedPointsError, glare
from .picks import read_setup
from .warp import REFERENCE, load_reference

CACHE_VERSION = 'scan-v3'  # bump when the scan's results change meaning


class Matcher:
    """SIFT matches between the reference CSS and a frame."""

    def __init__(self, ref):
        self.sift = cv2.SIFT_create(nfeatures=8000)
        self.k, self.d = self.sift.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), None)
        self.bf = cv2.BFMatcher()

    def match(self, frame):
        """Return (ref_pts, video_pts) that agree with a loose homography."""
        none = np.empty((0, 2)), np.empty((0, 2))
        g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        k, d = self.sift.detectAndCompute(g, None)
        if d is None or len(k) < 10:
            return none
        good = [a for a, b in self.bf.knnMatch(self.d, d, k=2) if a.distance < 0.8 * b.distance]
        if len(good) < 10:
            return none
        pr = np.float64([self.k[a.queryIdx].pt for a in good])
        pv = np.float64([k[a.trainIdx].pt for a in good])
        _, inl = cv2.findHomography(pr, pv, cv2.RANSAC, 15)
        if inl is None:
            return none
        inl = inl.ravel().astype(bool)
        return pr[inl], pv[inl]


def scan_video(video_path, box, matcher, glare_boxes, step_s=0.5, min_inliers=60):
    """Read the video once, every step_s seconds, looking only inside box."""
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


def _cache_key(paths, *values):
    """Changes when anything the video scan depends on changes."""
    h = hashlib.sha1()
    for path in paths:
        st = os.stat(path)
        h.update(f'{os.path.basename(path)}:{st.st_size}:{st.st_mtime_ns}'.encode())
    h.update(repr(values).encode())
    return h.hexdigest()


def scan_params(video, setup, reference=REFERENCE):
    """What the scan depends on: corners, glares, screen box, glare boxes, cache key."""
    corners, glares = read_setup(setup)
    cap = cv2.VideoCapture(video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    margin = 60  # screen edges bulge out past the corners; rounding to 20 px keeps small
    #              corner adjustments from invalidating the cache
    x0, y0 = np.maximum((corners.min(0) - margin) // 20 * 20, 0).astype(int)
    x1, y1 = np.minimum(-((-(corners.max(0) + margin)) // 20) * 20, [W, H]).astype(int)
    box = (int(x0), int(y0), int(x1), int(y1))
    gboxes = glare.glare_boxes(glares, (H, W))
    key = _cache_key([video, str(reference)], box, [(round(x, 1), round(y, 1)) for x, y in glares], CACHE_VERSION)
    return corners, glares, box, gboxes, key


def scan_is_current(video, setup, cache, reference=REFERENCE):
    if not (os.path.exists(setup) and os.path.exists(cache)):
        return False
    try:
        return str(np.load(cache)['key']) == scan_params(video, setup, reference)[4]
    except (CurvedPointsError, KeyError, OSError):
        return False


def run_scan(video, setup, cache, glare_out, reference=REFERENCE, force=False):
    """The scan (from cache when current). Also fits glare if any were picked."""
    corners, glares, box, gboxes, key = scan_params(video, setup, reference)
    print(f'setup: {len(glares)} glare(s) to remove')
    if not force and os.path.exists(cache) and str(np.load(cache)['key']) == key:
        print('using cached video scan')
        c = np.load(cache)
        std, best, pr, pv, hit_times = c['std'], c['best'], c['pr'], c['pv'], c['hit_times']
    else:
        print('scanning video (a few minutes)...')
        sc = scan_video(video, box, Matcher(load_reference(reference)), gboxes)
        if not sc['PR']:
            raise CurvedPointsError('no character select frames found in the video')
        good = consistent_css_frames(sc['PR'], sc['PV'])
        dropped = [t for k, t in enumerate(sc['hit_times']) if k not in good]
        if dropped:
            print('  ignoring false character select matches at ' + ', '.join(f'{t:.1f}s' for t in dropped))
        if not good:
            raise CurvedPointsError('no consistent character select frames found in the video')
        std, hit_times = sc['std'], np.array([sc['hit_times'][k] for k in good])
        pr, pv = np.vstack([sc['PR'][k] for k in good]), np.vstack([sc['PV'][k] for k in good])
        best = sc['hit_frames'][max((k for k in good if sc['hit_frames'][k] is not None),
                                    key=lambda k: len(sc['PR'][k]))]
        model = None
        if glares:
            print('fitting glare...')
            model = glare.fit(sc['crops'], gboxes, glares, sc['frame_idx'], sc['fps'])
            if model is not None:
                np.savez_compressed(glare_out, **model)
                print(f'  saved {glare_out}')
        if model is None and os.path.exists(glare_out):
            os.remove(glare_out)
        del sc
        np.savez_compressed(cache, key=key, std=std, best=best, pr=pr, pv=pv, hit_times=hit_times)
    print('  character select at ' + ', '.join(f'{t:.1f}s' for t in hit_times))
    return {'corners': corners, 'glares': glares, 'box': box, 'std': std, 'best': best,
            'pr': pr, 'pv': pv, 'hit_times': hit_times}
