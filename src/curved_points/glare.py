"""Remove fixed glare (reflections on the CRT glass) from video frames.

Assumes the camera and lights don't move. Each glare is picked by hand (its
center, in the editor) and handled in a small box around that point:

1. Glare image: per pixel and channel, the 5th-percentile brightness over
   sampled frames. The game picture often goes dark, the reflection never
   does, so this is roughly the glare alone. The spot is the bright region
   containing the picked point.
2. Glare strength: the phone's auto-exposure changes how bright the glare
   looks. Pixels just inside each spot are compared with pixels just outside
   it, giving one fixed factor per spot and color channel (median over the
   video) and one shared strength per sampled frame, smoothed over ~2 s.

Subtraction happens in pixel values (not linear light: the phone's tone curve
is unknown and assuming sRGB made it much worse). Pixels clipped to white
inside a spot can't be recovered and are filled from their surroundings.

The scan builds the model (glare.npz in the video's folder); rendering applies it.
"""
import cv2
import numpy as np

CLIP = 245     # brighter than this inside a spot = lost, fill it in
BOX = 120      # half-size of the box analyzed around each picked glare center


def glare_boxes(centers, frame_shape):
    h, w = frame_shape[:2]
    boxes = []
    for cx, cy in centers:
        x0, y0 = max(int(cx) - BOX, 0), max(int(cy) - BOX, 0)
        x1, y1 = min(int(cx) + BOX, w), min(int(cy) + BOX, h)
        boxes.append((x0, y0, x1, y1))
    return boxes


def _spot_from_seed(G, seed, threshold):
    """The bright region of the glare image that contains (or is nearest to) the seed."""
    gmax = G.max(2)
    dark = np.percentile(gmax, 20)  # most of the box is ordinary screen
    cand = cv2.GaussianBlur(gmax, (0, 0), 2) > dark + threshold
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab = cv2.connectedComponents(cand)
    sx, sy = int(seed[0]), int(seed[1])
    k = lab[sy, sx]
    if k == 0:
        ys, xs = np.nonzero(lab)
        if len(xs) == 0:
            return None, dark
        j = np.argmin((xs - sx) ** 2 + (ys - sy) ** 2)
        if (xs[j] - sx) ** 2 + (ys[j] - sy) ** 2 > 30 ** 2:
            return None, dark
        k = lab[ys[j], xs[j]]
    return lab == k, dark


class _Spot:
    def __init__(self, box, G, seed, threshold):
        self.box = box
        spot, dark = _spot_from_seed(G, seed, threshold)
        self.ok = spot is not None
        if not self.ok:
            return
        gmax = G.max(2)
        near = cv2.dilate(spot.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        base = np.median(G[~near & (gmax < dark + 20)], axis=0)
        m = cv2.dilate(spot.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)
        self.mask = cv2.GaussianBlur(m, (0, 0), 2.5)
        self.layer = (np.maximum(G - base, 0) * self.mask[..., None]).astype(np.float32)
        self.area = int(spot.sum())
        # rings just inside / just outside the spot, for strength estimates
        core = self.mask > 0.95
        self.inner = core & ~(cv2.erode(core.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        outer = (self.mask < 0.02) & (cv2.dilate(core.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0)
        self.o = outer.astype(np.float32)
        self.o_cov = cv2.blur(self.o, (25, 25))

    def ring_samples(self, crop):
        """(glare amount L, observed excess D) per inner-ring pixel and channel."""
        ff = crop.astype(np.float32)
        est = cv2.blur(ff * self.o[..., None], (25, 25)) / np.maximum(self.o_cov, 1e-3)[..., None]
        ok = self.inner & (crop.max(2) < CLIP) & (self.o_cov > 0.05)
        return self.layer[ok], ff[ok] - est[ok]


def fit(crops, boxes, centers, frame_idx, fps, threshold=40, smooth_s=2.0):
    """Build the glare model from per-glare crop stacks (each T x h x w x 3, uint8)."""
    spots = []
    for stack, box, (cx, cy) in zip(crops, boxes, centers):
        stack = np.asarray(stack)
        k = max(0, int(round(0.05 * (len(stack) - 1))))
        G = np.partition(stack, k, axis=0)[k].astype(np.float32)
        s = _Spot(box, G, (cx - box[0], cy - box[1]), threshold)
        print(f'  glare at ({cx:.0f}, {cy:.0f}): ' + (f'{s.area} px' if s.ok else 'nothing bright found here, skipped'))
        spots.append((s, stack))
    spots = [(s, st) for s, st in spots if s.ok]
    if not spots:
        return None

    T = len(frame_idx)
    g = np.full(T, np.nan)
    r = np.full((T, len(spots), 3), np.nan)
    for t in range(T):
        Ls, Ds = [], []
        for j, (s, st) in enumerate(spots):
            L, D = s.ring_samples(st[t])
            Ls.append(L)
            Ds.append(D)
            for c in range(3):
                keep = L[:, c] > 15
                if keep.sum() >= 40:
                    r[t, j, c] = np.median(D[keep, c] / L[keep, c])
        L, D = np.concatenate(Ls).ravel(), np.concatenate(Ds).ravel()
        if (L > 30).sum() >= 100:
            g[t] = np.median(D[L > 30] / L[L > 30])
    valid = np.isfinite(g) & (g > 0.05)
    F = np.nan_to_num(np.nanmedian(r[valid] / g[valid, None, None], axis=0), nan=1.0)
    step = frame_idx[1] - frame_idx[0] if T > 1 else 1
    win = int(round(smooth_s * fps / step)) | 1
    gv = np.where(valid, g, np.nan)
    padded = np.pad(gv, win // 2, mode='edge')
    g_smooth = np.array([np.nanmedian(w) if np.isfinite(w).any() else np.nan
                         for w in (padded[j:j + win] for j in range(T))])
    g_smooth = np.nan_to_num(g_smooth, nan=float(np.nanmedian(gv)))
    print(f'  glare strength over time: median {np.median(g_smooth):.2f}, '
          f'range {g_smooth.min():.2f}..{g_smooth.max():.2f}')

    model = {'n': np.array(len(spots)), 'F': F.astype(np.float32),
             'g_frames': np.asarray(frame_idx), 'g_smooth': g_smooth.astype(np.float32)}
    for j, (s, _) in enumerate(spots):
        model[f'box_{j}'] = np.array(s.box)
        model[f'layer_{j}'] = s.layer
        model[f'mask_{j}'] = s.mask.astype(np.float32)
    return model


class Deglarer:
    """Subtracts glare from full video frames using a model saved by fit()."""

    def __init__(self, path):
        d = np.load(path)
        n = int(d['n'])
        self.boxes = [tuple(int(v) for v in d[f'box_{j}']) for j in range(n)]
        self.layers = [d[f'layer_{j}'] for j in range(n)]
        self.masks = [d[f'mask_{j}'] for j in range(n)]
        self.F = d['F']
        self.g_frames = d['g_frames']
        self.g_smooth = d['g_smooth']

    def apply(self, frame, frame_idx):
        g = float(np.interp(frame_idx, self.g_frames, self.g_smooth))
        out = frame.copy()
        for (x0, y0, x1, y1), layer, m, F in zip(self.boxes, self.layers, self.masks, self.F):
            crop = out[y0:y1, x0:x1]
            sub = np.clip(crop.astype(np.float32) - (F * g) * layer, 0, 255).astype(np.uint8)
            lost = ((crop.max(2) >= CLIP) & (m > 0.3)).astype(np.uint8)
            if lost.any():
                sub = cv2.inpaint(sub, cv2.dilate(lost, np.ones((5, 5), np.uint8)), 7, cv2.INPAINT_TELEA)
            out[y0:y1, x0:x1] = sub
        return out
