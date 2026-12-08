"""Apply a calibration from calibrate.py to every frame of a video, keeping the audio."""
import subprocess

import click
import cv2
import numpy as np


@click.command()
@click.option('--video', default='vids/VID_20261107_160722.mp4', help='CRT video to unwarp.')
@click.option('--calibration', default='vids/calibration.npz', help='Lookup table from calibrate.py.')
@click.option('--out', default='vids/unwarped.mp4', help='Output video path.')
@click.option('--crf', default=18, help='x264 quality (lower is better).')
def main(video, calibration, out, crf):
    cal = np.load(calibration)
    mx, my = cal['map_x'], cal['map_y']
    h, w = mx.shape
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    ff = subprocess.Popen([
        'ffmpeg', '-v', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-',
        '-i', video, '-map', '0:v', '-map', '1:a?', '-c:a', 'copy',
        '-c:v', 'libx264', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-shortest', out,
    ], stdin=subprocess.PIPE)
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        ff.stdin.write(cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderValue=0).tobytes())
        n += 1
    ff.stdin.close()
    ff.wait()
    print(f'wrote {n} frames to {out}')


if __name__ == '__main__':
    main()
