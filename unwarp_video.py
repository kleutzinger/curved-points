"""Apply a calibration from calibrate.py to every frame of a video, keeping the audio."""
import os
import subprocess

import click
import cv2
import numpy as np

import deglare


def render(video, calibration, out, crf=18, seconds=None, start=0.0, glare_path=None):
    """Unwarp video[start : start + seconds] (whole video by default) into out."""
    cal = np.load(calibration)
    mx, my = cal['map_x'], cal['map_y']
    h, w = mx.shape
    dg = deglare.Deglarer(glare_path) if glare_path and os.path.exists(glare_path) else None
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
    with click.progressbar(length=n_frames, label=f'rendering {out}') as bar:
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
    print(f'wrote {n} frames to {out}')
    return out


@click.command()
@click.option('--video', default='vids/VID_20261107_160722.mp4', help='CRT video to unwarp.')
@click.option('--calibration', default='vids/calibration.npz', help='Lookup table from calibrate.py.')
@click.option('--out', default='vids/unwarped.mp4', help='Output video path.')
@click.option('--crf', default=18, help='x264 quality (lower is better).')
@click.option('--start', type=float, default=0.0, help='Start this many seconds into the video.')
@click.option('--seconds', type=float, default=None, help='Only render N seconds.')
@click.option('--glare', 'glare_path', default='vids/glare.npz', help='Glare model from calibrate.py.')
@click.option('--deglare/--no-deglare', 'deglare_', default=None,
              help='Remove picked glare. Default: on if the glare model exists.')
def main(video, calibration, out, crf, start, seconds, glare_path, deglare_):
    if deglare_ is None:
        deglare_ = os.path.exists(glare_path)
    render(video, calibration, out, crf, seconds, start, glare_path if deglare_ else None)


if __name__ == '__main__':
    main()
