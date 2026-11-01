#!/usr/bin/env python3
"""
The negatives figure (Demo 3), laid out from blender/render_negatives.py's images: side
by side, each labelled with whom the gesture was made for and what turned it down
("Mug grasp → ✗ Scissors").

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
from compose_hero import LABEL, cell, text  # noqa: E402
from org_style import CROSS, INK, SURFACE, VERDICT_HEX, style  # noqa: E402

S = 1.55  # inches, a cell's side
GAP = 0.08


def compose(args):
    style()
    clips = json.loads((args.scenes / "negatives.json").read_text(encoding="utf-8"))["clips"]
    width, height = len(clips) * S + (len(clips) - 1) * GAP, S + LABEL
    fig = plt.figure(figsize=(width, height))
    for i, c in enumerate(clips):
        x = i * (S + GAP)
        cell(fig, Image.open(args.panels / f"{i}_{c['object']}.png").convert("RGBA"), x, LABEL, S, S)
        text(fig, [(f"{c['target'].capitalize()} grasp → ", INK), (CROSS + " ", VERDICT_HEX[c["verdict"]]),
                   (c["object"].capitalize(), INK)], x + S / 2, LABEL / 2)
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
