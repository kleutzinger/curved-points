# curved-points

Unwarp phone videos of Melee on a CRT into flat 73:60 video.

![phone frame on the left, unwarped and deglared frame on the right](docs/before_after.jpg)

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

## How it works

The screen border (green) is fitted with smooth curves between the four
corners (red).
The glare centers you pick (cyan) mark the reflections to remove.

![fitted screen border on a phone frame](docs/border.jpg)

The character select screen is unwarped and matched against a clean capture
to fit the warp. Here the unwarped frame is blended over the reference: where
they line up, the warp is right.

![unwarped character select blended over the clean reference](docs/css_vs_reference.jpg)

The fit step writes preview images of gameplay to `vids/SOME_VIDEO/debug/`,
without and with glare removal:

![gameplay without and with glare removal](docs/glare.jpg)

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
