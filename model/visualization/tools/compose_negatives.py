#!/usr/bin/env python3
"""
The negatives figure (Demo 3), laid out from blender/render_negatives.py's images: side
by side, all cropped alike to what they show, the floor fading out towards each cell's
edges as in the overview figure (compose_hero.faded), so the cells run into one another
with no edge between them. A red cross stands right beside each object; the page they go on says
what they are.

Usage (grasping env, from visualization/):
  python tools/compose_negatives.py [--panels <render dir>] [--scenes <scenes_negatives>] [--out <negatives.png>]
writes the PNG and a PDF beside it.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402
from compose_hero import FONT_PT, cell, crop_box, faded, text  # noqa: E402
from org_style import CROSS, SURFACE, VERDICT_HEX, style  # noqa: E402

S = 1.55  # inches, a cell's side
MARK_PT = FONT_PT + 3
MARK_GAP = 0.09  # inches, from the object's right edge to the middle of its cross
MARK_ROOM = 0.25  # how far past the object the crop reaches for the cross, as a share of the object's height


def compose(args):
    style()
    clips = json.loads((args.scenes / "negatives.json").read_text(encoding="utf-8"))["clips"]
    boxes = json.loads((args.panels / "boxes.json").read_text(encoding="utf-8"))
    width, height = len(clips) * S, S
    fig = plt.figure(figsize=(width, height))
    names = [f"{i}_{c['object']}" for i, c in enumerate(clips)]
    size = Image.open(args.panels / f"{names[0]}.png").size
    room = [[b["object"][2], b["object"][1], b["object"][2] + MARK_ROOM * (b["object"][3] - b["object"][1]), b["object"][3]]
            for b in map(boxes.get, names)]
    left, top, right, bottom = box = crop_box([boxes[n]["view"] for n in names] + room, 1.0, size)
    for i, (c, name) in enumerate(zip(clips, names)):
        full = Image.open(args.panels / f"{name}.png").convert("RGBA")
        _, y0, x1, y1 = boxes[name]["object"]
        x = i * S
        cell(fig, faded(full, Image.open(args.panels / f"{name}_content.png").convert("RGBA"), box), x, 0, S, S)
        scale = S / (right - left)
        text(fig, [(CROSS, VERDICT_HEX[c["verdict"]])], x + (x1 - left) * scale + MARK_GAP,
             S - ((y0 + y1) / 2 - top) * scale, size=MARK_PT)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(args.out.with_suffix(suffix), dpi=args.dpi, facecolor=SURFACE)
    print(f"wrote {args.out.with_suffix('.png')} and .pdf, {width:.2f} x {height:.2f} in")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panels", type=Path, default=paths.BLENDER_OUT / "negatives" / "panels")
    p.add_argument("--scenes", type=Path, default=paths.BLENDER_OUT / "scenes_negatives")
    p.add_argument("--out", type=Path, default=paths.BLENDER_OUT / "negatives" / "negatives.png")
    p.add_argument("--dpi", type=int, default=300)
    compose(p.parse_args())


if __name__ == "__main__":
    main()
