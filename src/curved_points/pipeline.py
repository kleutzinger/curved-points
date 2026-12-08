"""Steps that combine the pieces: border detection and the fit with its preview images."""
import glob
import os

import cv2
import numpy as np

from . import glare
from .border import fit_border, read_border, write_border
from .warp import REFERENCE, Model, build_lut, clean_edges, fit_model, load_reference


def detect_border(scan, path, redetect=False):
    """Auto-detect the border into path unless it exists (e.g. hand-edited). Returns the outline."""
    if redetect or not os.path.exists(path):
        write_border(path, scan['corners'], fit_border(scan['std'], scan['box'], scan['corners']))
        print(f'wrote auto-detected border to {path}')
    else:
        print(f'using border from {path}')
    return read_border(path)


def duration(video):
    cap = cv2.VideoCapture(video)
    return cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)


def preview_times(video, n=4):
    """Times spread through the video for preview frames."""
    return [round(duration(video) * f) for f in np.linspace(0.15, 0.85, n)]


def fit(video, scan, outline, out, debug_dir, glare_path, notch=0.25, corner_radius=72,
        exact_edge=False, reference=REFERENCE):
    """Fit the warp, save the lookup table and write preview images. Returns the image paths."""
    best = scan['best']
    print('fitting...')
    model = Model(best.shape)
    p, stats = fit_model(model, scan['pr'], scan['pv'], outline, best.shape)
    for k, v in stats.items():
        print(f'  {k}: {v:.2f}' if isinstance(v, float) else f'  {k}: {v}')
    print(f'  visible area in output px: x {p[12]:.0f}..{p[13]:.0f}, y {p[14]:.0f}..{p[15]:.0f}')

    mx, my = build_lut(model, p, outline, best.shape)
    if not exact_edge:
        before = (mx >= 0).sum()
        mx, my, (x0, x1, y0, y1), black = clean_edges(mx, my, corner_radius, notch)
        print(f'  clean edge: x {x0}..{x1}, y {y0}..{y1}, radius {corner_radius}, notch {notch} '
              f'(trims {100 * (1 - (mx >= 0).sum() / before):.1f}% of visible pixels, '
              f'{100 * black:.1f}% of the frame shows black notch)')
    np.savez_compressed(out, map_x=mx, map_y=my, params=p)
    print(f'saved {out}')
    return write_previews(video, scan, outline, mx, my, debug_dir, glare_path, reference)


def write_previews(video, scan, outline, mx, my, debug_dir, glare_path, reference=REFERENCE):
    """Border on a CSS frame, unwarped CSS over the reference, and a few gameplay frames."""
    os.makedirs(debug_dir, exist_ok=True)
    for old in glob.glob(os.path.join(debug_dir, 'gameplay_*.png')):
        os.remove(old)
    paths = []

    def save(name, img):
        paths.append(os.path.join(debug_dir, name))
        cv2.imwrite(paths[-1], img)

    best = scan['best']
    dbg = best.copy()
    cv2.polylines(dbg, [outline.round().astype(np.int32)], True, (0, 255, 0), 2)
    for x, y in scan['corners']:
        cv2.circle(dbg, (int(x), int(y)), 6, (0, 0, 255), -1)
    for x, y in scan['glares']:
        cv2.drawMarker(dbg, (int(x), int(y)), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 14, 2)
    save('border.png', dbg)
    warped = cv2.remap(best, mx, my, cv2.INTER_LINEAR, borderValue=0)
    save('css_vs_reference.png', cv2.addWeighted(warped, 0.5, load_reference(reference), 0.5, 0))

    dg = glare.Deglarer(glare_path) if os.path.exists(glare_path) else None
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    for t in preview_times(video):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            continue
        img = cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderValue=0)
        if dg is not None:
            fixed = cv2.remap(dg.apply(f, int(round(t * fps))), mx, my, cv2.INTER_LINEAR, borderValue=0)
            img = np.hstack([img, fixed])
        save(f'gameplay_{t}s.png', img)
    print(f'preview images in {debug_dir}/' + (' (gameplay: without | with glare removal)' if dg else ''))
    return paths
