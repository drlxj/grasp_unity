#!/usr/bin/env python3
"""
The overview figure (Demo 1), laid out from blender/render_hero.py's panels, every one
seen through the participant's eyes: a grid of cells under two one-line headings, no
other text but the verdict marks.

  out of reach / in reach   three rows, each one trial's gesture out of reach beside its
                            grasp in reach, by how far the hand moved: little, the mean,
                            about the most
  compatibility             per orientation of one mug, the mug out of reach with the
                            gesture made for it, beside the posture frozen at a
                            replacement object that did not fit, marked with its verdict:
                            a red cross turned down at a distance, an amber check-to-cross
                            accepted at a distance and failed in reach

Usage (grasping env, from visualization/):
  python tools/compose_hero.py [--panels <render dir>] [--no-heat] [--out <hero.png>]
writes the PNG and a PDF beside it. The in-reach cells show contact on the object
unless --no-heat.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402
from org_style import CHECK, CROSS, FONT, INK, SURFACE, VERDICT_HEX, style  # noqa: E402

# Inches. A left cell is H square (render_hero.ASPECT); the right column's two rows
# share the left's three, so its cells are about 1.5 H square.
H = 1.3
GAP = 0.01            # between cells: no frames, so they may all but touch
SECTION = 0.28        # between the two halves
HEADING = 0.24        # above the grid
FONT_PT = 8.0
MARK_PT = 13.0
MARKS = {"incompatible": CROSS, "wrong orientation": f"{CHECK}→{CROSS}"}


def cell(fig, image, x, y, w, h):
    """A cell's image at inches (x, y) bottom left."""
    # Laid on the page first: matplotlib resampling the alpha itself leaves a faint box
    # round the image.
    flat = Image.new("RGBA", image.size, SURFACE)
    flat.alpha_composite(image)
    W, Hf = fig.get_size_inches()
    ax = fig.add_axes((x / W, y / Hf, w / W, h / Hf))
    ax.imshow(flat.convert("RGB"), interpolation="lanczos")
    ax.set_axis_off()
    ax.patch.set_visible(False)


def heading(fig, text, x0, x1, y):
    fig.text((x0 + x1) / 2, y, text, fontsize=FONT_PT, color=INK, ha="center", va="bottom",
             transform=fig.dpi_scale_trans)


def mark(fig, verdict, x, y):
    """The verdict's mark, its top right corner at inches (x, y)."""
    fig.text(x, y, MARKS[verdict], fontsize=MARK_PT, family=FONT, color=VERDICT_HEX[verdict],
             ha="right", va="top", transform=fig.dpi_scale_trans)


def compose(args):
    style()
    load = lambda name: Image.open(args.panels / f"{name}.png").convert("RGBA")  # noqa: E731
    spec = json.loads((args.scenes / "hero.json").read_text(encoding="utf-8"))
    grid_h = 3 * H + 2 * GAP
    big = (grid_h - GAP) / 2
    left = 2 * H + GAP
    width = left + SECTION + 2 * big + GAP
    height = grid_h + HEADING
    fig = plt.figure(figsize=(width, height))

    # Out of reach / in reach, top row first.
    heading(fig, "out of reach / in reach", 0.0, left, grid_h + 0.06)
    ir = "ir" if args.no_heat else "ir_heat"
    for k in range(3):
        y = (2 - k) * (H + GAP)
        cell(fig, load(f"row{k}_oor"), 0.0, y, H, H)
        cell(fig, load(f"row{k}_{ir}"), H + GAP, y, H, H)

    # Compatibility.
    x = left + SECTION
    heading(fig, "compatibility", x, width, grid_h + 0.06)
    for g, gesture in enumerate(spec["gestures"]):
        y = (1 - g) * (big + GAP)
        cell(fig, load(f"gesture{g}"), x, y, big, big)
        cell(fig, load(f"gesture{g}_no"), x + big + GAP, y, big, big)
        mark(fig, gesture["no"]["verdict"], width - 0.04, y + big - 0.02)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(args.out.with_suffix(suffix), dpi=args.dpi, facecolor=SURFACE)
    print(f"wrote {args.out.with_suffix('.png')} and .pdf, {width:.2f} x {height:.2f} in")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panels", type=Path, default=paths.BLENDER_OUT / "hero" / "panels")
    p.add_argument("--scenes", type=Path, default=paths.BLENDER_OUT / "scenes_hero",
                   help="the export the panels were rendered from, for the verdicts")
    p.add_argument("--no-heat", action="store_true", help="the in-reach objects plain grey")
    p.add_argument("--out", type=Path, default=paths.BLENDER_OUT / "hero" / "hero.png")
    p.add_argument("--dpi", type=int, default=300)
    compose(p.parse_args())


if __name__ == "__main__":
    main()
