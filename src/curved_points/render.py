"""Apply a lookup table (and optional glare removal) to video frames, keeping the audio."""
import os
import subprocess

import click
import cv2
import numpy as np

from .glare import Deglarer


def render(video, calibration, out, crf=18, seconds=None, start=0.0, glare_path=None):
    """Unwarp video[start : start + seconds] (whole video by default) into out."""
    cal = np.load(calibration)
    mx, my = cal['map_x'], cal['map_y']
    h, w = mx.shape
    dg = Deglarer(glare_path) if glare_path and os.path.exists(glare_path) else None
    print('glare removal: ' + ('on' if dg else 'off'))
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = int(round(start * fps))
    if first:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    n_frames = min(round(seconds * fps), total - first) if seconds else max(total - first, 0)
    ff = subprocess.Popen([
        'ffmpeg', '-v', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-',
        '-ss', str(start), '-i', video, '-map', '0:v', '-map', '1:a?', '-c:a', 'aac',
        '-c:v', 'libx264', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-shortest', out,
    ], stdin=subprocess.PIPE)
    n = 0
    with click.progressbar(length=n_frames, label=f'rendering {os.path.relpath(out)}') as bar:
        while n < n_frames:
            ok, f = cap.read()
            if not ok:
                break
            if dg is not None:
                f = dg.apply(f, first + n)
            ff.stdin.write(cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderValue=0).tobytes())
            n += 1
            bar.update(1)
    ff.stdin.close()
    ff.wait()
    print(f'wrote {n} frames to {os.path.relpath(out)}')
    return out
