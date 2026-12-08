# curved-points

Unwarp phone videos of Melee on a CRT into flat 73:60 video.

Needs [uv](https://docs.astral.sh/uv/), plus `love`, `vlc` and `ffmpeg` on the PATH.

```
uv sync
uv run curved-points vids/SOME_VIDEO.mp4
```

This opens a menu that walks through each step (check screen corners and pick
glares in LOVE, scan, fit, preview, render) and shows which are done or out of
date. Everything for a video goes in `vids/SOME_VIDEO/`.

The screen corners are placed automatically; drag any that are off (glare or
on-screen HUD at a corner pulls it inward). `--no-auto-corners` to click them
yourself.

The video needs a few seconds of the character select screen: it's matched
against a clean one to work out the warp.

## Layout

```
src/curved_points/
  cli.py        the menu
  picks.py      screen corners + glare centers (setup.yaml), auto corners
  scan.py       the one pass over the video, character select matching
  border.py     screen border fitting (border.yaml), masks
  warp.py       warp model, fit, lookup table, clean rounded edge
  pipeline.py   border + fit steps and preview images
  glare.py      glare removal
  render.py     rendering video with the lookup table
  editor/       LOVE point editor (main.lua)
  data/         clean character select reference image
```
