# curved-points

Unwarp phone videos of Melee on a CRT into flat 73:60 video.

Needs [uv](https://docs.astral.sh/uv/), plus `love`, `vlc` and `ffmpeg` on the PATH.

```
uv sync
uv run run.py vids/SOME_VIDEO.mp4
```

`run.py` opens a menu that walks through each step (check screen corners and
pick glares in LOVE, scan, fit, preview, render) and shows which are done or
out of date. Everything for a video goes in `vids/SOME_VIDEO/`.

The screen corners are placed automatically; drag any that are off (glare or
on-screen HUD at a corner pulls it inward). `--no-auto-corners` to click them
yourself.

The video needs a few seconds of the character select screen: it's matched
against `vids/css_reference.png` to work out the warp.
