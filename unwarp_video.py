"""Apply a calibration from calibrate.py to every frame of a video, keeping the audio."""
import os
import subprocess

import click
import cv2
import numpy as np

import deglare


@click.command()
@click.option('--video', default='vids/VID_20261107_160722.mp4', help='CRT video to unwarp.')
@click.option('--calibration', default='vids/calibration.npz', help='Lookup table from calibrate.py.')
@click.option('--out', default='vids/unwarped.mp4', help='Output video path.')
@click.option('--crf', default=18, help='x264 quality (lower is better).')
@click.option('--seconds', type=float, default=None, help='Only render the first N seconds.')
@click.option('--glare', 'glare_path', default='vids/glare.npz', help='Glare model from calibrate.py.')
@click.option('--deglare/--no-deglare', 'deglare_', default=None,
              help='Remove picked glare. Default: on if the glare model exists.')
def main(video, calibration, out, crf, seconds, glare_path, deglare_):
    if deglare_ is None:
        deglare_ = os.path.exists(glare_path)
    dg = deglare.Deglarer(glare_path) if deglare_ else None
    print('glare removal: ' + ('on' if dg else 'off'))
    cal = np.load(calibration)
    mx, my = cal['map_x'], cal['map_y']
    h, w = mx.shape
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    max_frames = round(seconds * fps) if seconds else None
    limit = ['-t', str(seconds)] if seconds else []
    ff = subprocess.Popen([
        'ffmpeg', '-v', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-',
        '-i', video, '-map', '0:v', '-map', '1:a?', '-c:a', 'copy',
        '-c:v', 'libx264', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-shortest', *limit, out,
    ], stdin=subprocess.PIPE)
    n = 0
    while max_frames is None or n < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        if dg is not None:
            f = dg.apply(f, n)
        ff.stdin.write(cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderValue=0).tobytes())
        n += 1
    ff.stdin.close()
    ff.wait()
    print(f'wrote {n} frames to {out}')


if __name__ == '__main__':
    main()
