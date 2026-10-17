#!/usr/bin/env python3
"""
The overview video's row (Demo 2) as a page: the video on the left and, beside it at the
same height, the lineup (blender/render_lineup.py) shown one participant at a time, a
few lines of JS stepping through them. No text: the row is the dataset's size beside
how differently its participants grasp one object.

Usage (grasping env, from visualization/):
  python tools/lineup_page.py [--video <mp4>] [--lineup <dir of PNGs>] [--out <dir>/index.html]
        [--step 1.0]
writes the page with the video and the images copied beside it, so the folder stands alone.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402
from core import picks  # noqa: E402
from org_style import SURFACE  # noqa: E402

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Overview row</title>
<style>
  body {{ margin: 0; background: {surface}; }}
  .row {{ display: grid; grid-template-columns: 16fr 9fr; gap: 0; max-width: 1600px; margin: 0 auto; }}
  .row video, .row img {{ width: 100%; display: block; }}
  .row img {{ aspect-ratio: 1; object-fit: contain; }}
</style>
</head>
<body>
<div class="row">
  <video src="{video}" autoplay muted loop playsinline></video>
  <img id="lineup" src="{first}" alt="">
</div>
<script>
  const frames = {frames};
  frames.forEach(src => {{ new Image().src = src; }});  // preloaded, so no step flickers
  let i = 0;
  const img = document.getElementById("lineup");
  setInterval(() => {{ i = (i + 1) % frames.length; img.src = frames[i]; }}, {step_ms});
</script>
</body>
</html>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", type=Path, default=paths.BLENDER_OUT / "video_preview" / "flex" / "overview_eevee.mp4")
    p.add_argument("--lineup", type=Path, default=paths.BLENDER_OUT / "lineup" / picks.LINEUP_OBJECT)
    p.add_argument("--out", type=Path, default=paths.BLENDER_OUT / "demo2_page" / "index.html")
    p.add_argument("--step", type=float, default=1.0, help="seconds each participant is shown")
    args = p.parse_args()
    out = args.out.parent
    (out / "lineup").mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.video, out / args.video.name)
    frames = []
    for png in sorted(args.lineup.glob("*.png")):
        shutil.copy2(png, out / "lineup" / png.name)
        frames.append(f"lineup/{png.name}")
    if not frames:
        sys.exit(f"no PNGs in {args.lineup}")
    args.out.write_text(PAGE.format(surface=SURFACE, video=args.video.name, first=frames[0],
                                    frames=json.dumps(frames), step_ms=round(args.step * 1000)), encoding="utf-8")
    print(f"wrote {args.out}: the video and {len(frames)} images, {args.step:g} s each")


if __name__ == "__main__":
    main()
