"""The curved-points menu: curved-points vids/SOME_VIDEO.mp4

Everything for a video lives in a folder next to it (vids/SOME_VIDEO/):
  setup.yaml        screen corners + glare centers (picked in the editor)
  border.yaml       screen border (auto-detected, editable in the editor)
  setup_frame.png   still image of the TV the editor shows
  scan_cache.npz    the one slow pass over the video
  calibration.npz   the warp
  glare.npz         glare model (only if glares were picked)
  debug/            preview images
  preview.mp4, SOME_VIDEO_unwarped.mp4

Each step shows whether it's done, out of date or still to do, and can be
rerun on its own. Steps needing you open the editor (LOVE) and continue once
you close its window; previews (images and video) open in VLC.
"""
import os
import shutil
import subprocess
from importlib.resources import files

import click
import cv2

from . import CurvedPointsError, picks, pipeline, scan
from .render import render
from .warp import REFERENCE

EDITOR = files(__package__) / 'editor'


class Job:
    """One video and its work folder."""

    def __init__(self, video, reference=REFERENCE, notch=0.25, corner_radius=72, auto_corners=True):
        self.video = os.path.abspath(video)
        self.reference = reference
        self.notch, self.corner_radius, self.auto_corners = notch, corner_radius, auto_corners
        stem = os.path.splitext(os.path.basename(video))[0]
        self.dir = os.path.join(os.path.dirname(self.video), stem)
        os.makedirs(self.dir, exist_ok=True)
        p = lambda name: os.path.join(self.dir, name)
        self.setup, self.setup_frame, self.border = p('setup.yaml'), p('setup_frame.png'), p('border.yaml')
        self.cache, self.calibration, self.glare = p('scan_cache.npz'), p('calibration.npz'), p('glare.npz')
        self.debug, self.preview, self.output = p('debug'), p('preview.mp4'), p(f'{stem}_unwarped.mp4')

    # ---- status ----
    @staticmethod
    def _mtime(path):
        return os.path.getmtime(path) if os.path.exists(path) else None

    def glare_count(self):
        try:
            return len(picks.read_setup(self.setup)[1])
        except (CurvedPointsError, OSError, KeyError, TypeError):
            return None

    def setup_ok(self):
        return self.glare_count() is not None

    def scan_ok(self):
        return self.setup_ok() and scan.scan_is_current(self.video, self.setup, self.cache, self.reference)

    def fit_state(self):
        t = self._mtime(self.calibration)
        if t is None:
            return 'todo'
        deps = [self._mtime(x) for x in (self.cache, self.border)]
        return 'done' if self.scan_ok() and all(d is not None and d <= t for d in deps) else 'out of date'

    def render_state(self, path):
        t, c = self._mtime(path), self._mtime(self.calibration)
        if t is None:
            return 'todo'
        return 'done' if c is not None and c <= t else 'out of date'

    # ---- steps ----
    def pick_setup(self):
        if not os.path.exists(self.setup_frame):
            print('making the setup image...')
            cv2.imwrite(self.setup_frame, picks.setup_frame(self.video))
        if self.auto_corners and not os.path.exists(self.setup):
            print('guessing the screen corners...')
            picks.write_setup(self.setup, picks.auto_corners(self.video))
            corner_help = ('  Corners: already placed automatically. Check each sits at the middle of its rounded\n'
                           '           corner, on the screen edge; left-drag any that are off (glare or HUD at a\n'
                           '           corner pulls it inward)\n')
        else:
            corner_help = '  Corners: right-click the 4 screen corners (middle of each rounded corner, on the screen edge)\n'
        print('\nIn the LOVE window:\n' + corner_help +
              '  Glares:  right-click the center of each glare to remove (optional, none is fine)\n'
              '  Export, then close the window.')
        edit(self.setup_frame, self.setup)
        if not self.setup_ok():
            print(f'! {self.setup} needs all 4 corners; pick again')

    def require_setup(self):
        if not self.setup_ok():
            raise CurvedPointsError('pick the screen corners first (step 1)')

    def scan(self, force=False):
        self.require_setup()
        return scan.run_scan(self.video, self.setup, self.cache, self.glare, self.reference, force=force)

    def make_border(self, redetect=False):
        return pipeline.detect_border(self.scan(), self.border, redetect)

    def edit_border(self):
        if not os.path.exists(self.border):
            self.make_border()
        print('\nIn the LOVE window: left-drag points onto the screen edge, Export, then close the window.')
        edit(self.setup_frame, self.border)

    def fit(self, show=True):
        result = self.scan()
        outline = pipeline.detect_border(result, self.border)
        paths = pipeline.fit(self.video, result, outline, self.calibration, self.debug, self.glare,
                             self.notch, self.corner_radius, reference=self.reference)
        if show:
            view_images(paths)

    def require_fit(self):
        if self.fit_state() != 'done':
            print('fit is not up to date; fitting first')
            self.fit(show=False)

    def show_previews(self):
        paths = sorted(os.path.join(self.debug, f) for f in os.listdir(self.debug)) if os.path.isdir(self.debug) else []
        if not paths:
            print('no preview images yet: run the fit first')
            return
        # border first, then the character select check, then gameplay
        view_images(sorted(paths, key=lambda p: (0 if 'border' in p else 1 if 'css' in p else 2, p)))

    def render_preview(self):
        self.require_fit()
        dur = pipeline.duration(self.video)
        start = click.prompt('  start at (seconds)', default=pipeline.preview_times(self.video)[1], type=float)
        length = click.prompt('  length (seconds)', default=20.0, type=float)
        render(self.video, self.calibration, self.preview, seconds=min(length, dur - start),
               start=start, glare_path=self.glare)
        play(self.preview)

    def render_full(self):
        self.require_fit()
        print(f'rendering all {pipeline.duration(self.video) / 60:.1f} min '
              '(roughly real time, ~2x longer with glare removal)')
        render(self.video, self.calibration, self.output, glare_path=self.glare)
        print(f'done: {os.path.relpath(self.output)}')

    def play_full(self):
        if os.path.exists(self.output):
            play(self.output)
        else:
            print('no full video yet')

    def run_all(self):
        if not self.setup_ok():
            self.pick_setup()
            self.require_setup()
        if not self.scan_ok():
            self.scan()
        if self.fit_state() != 'done':
            self.fit()
        if self.render_state(self.output) != 'done' and click.confirm('render the full video now?', default=False):
            self.render_full()

    def rescan(self):
        self.scan(force=self.scan_ok() and click.confirm('scan is up to date; rescan anyway?', default=False))

    def reset(self):
        """Delete everything made for this video (picks, border, scan, fit, renders) to start over."""
        found = sorted(os.path.relpath(os.path.join(root, f), self.dir)
                       for root, _, names in os.walk(self.dir) for f in names)
        if not found:
            print('nothing to delete')
            return
        print(f'This deletes everything in {os.path.relpath(self.dir)}/ (the video itself is kept):')
        for f in found:
            print(f'  {f}')
        print('including your corner/glare picks and any border edits, and rendered videos.')
        if click.prompt('type DELETE to confirm', default='', show_default=False) != 'DELETE':
            print('cancelled')
            return
        shutil.rmtree(self.dir)
        os.makedirs(self.dir)
        print('deleted; starting over')


def edit(image, yaml_path):
    """Open the point editor on image + yaml_path; returns when its window is closed."""
    subprocess.run(['love', str(EDITOR), os.path.abspath(image), os.path.abspath(yaml_path)],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def view_images(paths):
    print('opening previews in VLC (n / p for next / previous image)')
    subprocess.Popen(['vlc', '--image-duration=-1', '--no-video-title-show', *paths],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def play(path):
    subprocess.Popen(['vlc', '--loop', path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


STATE_COLORS = {'done': 'green', 'todo': 'yellow', 'out of date': 'red'}


def tag(state):
    return click.style(f'[{state}]', fg=STATE_COLORS.get(state, 'white'))


def menu(job):
    """Show the menu with each step's status; return the chosen key."""
    n = job.glare_count()
    glare_note = '' if n is None else f' ({n} glare{"s" * (n != 1)} picked)'
    click.echo(f'\n{click.style("curved-points", bold=True)}  '
               f'{os.path.relpath(job.video)}  ->  {os.path.relpath(job.dir)}/')
    rows = [
        ('1', 'pick screen corners & glares (LOVE)', tag('done' if n is not None else 'todo') + glare_note),
        ('2', 'scan video (slow, cached)', tag('done' if job.scan_ok() else 'todo')),
        ('3', 'edit border (LOVE)', tag('done' if os.path.exists(job.border) else 'todo')),
        ('4', 'redetect border (discard edits)', ''),
        ('5', 'fit warp + show previews', tag(job.fit_state())),
        ('6', 'show previews again', ''),
        ('7', 'render a preview clip + play it', tag(job.render_state(job.preview))),
        ('8', 'render full video', tag(job.render_state(job.output))),
        ('9', 'play full video', ''),
        ('a', 'run everything that is not done', ''),
        ('D', 'delete all work for this video, start over', ''),
        ('q', 'quit', ''),
    ]
    for k, label, state in rows:
        click.echo(f'  {k}  {label:<38} {state}')
    choice = click.prompt('choose', default='a', show_default=True).strip()
    return choice if choice == 'D' else choice.lower()  # only D is case-sensitive


@click.command()
@click.argument('video', type=click.Path(exists=True, dir_okay=False))
@click.option('--notch', default=0.25, show_default=True,
              help='Fraction of each edge allowed to show black instead of cutting the side in.')
@click.option('--corner-radius', default=72, show_default=True, help='Corner radius of the clean edge.')
@click.option('--auto-corners/--no-auto-corners', default=True, show_default=True,
              help='Place the screen corners automatically (a few seconds) before opening the editor, '
                   'so you only adjust the ones that are off.')
def main(video, notch, corner_radius, auto_corners):
    """Unwarp a phone video of Melee on a CRT into flat 73:60 video."""
    job = Job(video, notch=notch, corner_radius=corner_radius, auto_corners=auto_corners)
    actions = {
        '1': job.pick_setup, '2': job.rescan, '3': job.edit_border,
        '4': lambda: job.make_border(redetect=True), '5': job.fit, '6': job.show_previews,
        '7': job.render_preview, '8': job.render_full, '9': job.play_full,
        'a': job.run_all, 'D': job.reset,
    }
    while True:
        choice = menu(job)
        if choice in ('q', 'quit', 'exit'):
            return
        action = actions.get(choice)
        if action is None:
            click.echo('?')
            continue
        try:
            action()
        except CurvedPointsError as e:
            click.echo(click.style(f'! {e}', fg='red'))
        except click.Abort:
            click.echo()
