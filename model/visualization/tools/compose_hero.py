#!/usr/bin/env python3
"""
The overview figure (Demo 1), laid out from blender/render_hero.py's panels: a grid of
cells under two one-line headings, no other text.

  out of reach / in reach   three rows, each one trial's gesture out of reach beside its
                            grasp in reach (contact coloured), by how far the hand moved:
                            little, the mean, the most; with --photo, a column of the VR
                            setup photo before them
  compatibility             per orientation of one mug, the gesture made for it (big,
                            grey), and under it the posture frozen at two replacement
                            objects, coloured by verdict

Usage (grasping env, from visualization/):
  python tools/compose_hero.py [--panels <render dir>] [--photo [<png>]] [--out <hero.png>]
writes the PNG and a PDF beside it.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402
from org_style import INK, SURFACE, style  # noqa: E402

MOCK_PHOTO = Path(r"E:\PythonCodes\Materials\MOCK_image.png")  # until the real photo is in

# Inches. Every cell is H tall and ASPECT * H wide (render_hero.CELL_ASPECT); a gesture
# spans two cells each way, its two outcomes under it.
H, ASPECT, PHOTO_ASPECT = 0.75, 1.4, 1.0
GAP = 0.05            # between cells
SECTION = 0.28        # between the two halves
GESTURE_GAP = 0.16    # between the two gestures
HEADING = 0.24        # above the grid
FONT_PT = 8.0
CELL = "#f1f1ef"      # behind every cell


def cell(fig, image, x, y, w, h, contain=False):
    """A cell's background at inches (x, y) bottom left, and its image, filling it or fit inside."""
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                  transform=fig.dpi_scale_trans, facecolor=CELL, edgecolor="none", zorder=-1))
    # Laid on the cell's colour first: matplotlib resampling the alpha itself leaves a
    # faint box round the image.
    flat = Image.new("RGBA", image.size, CELL)
    flat.alpha_composite(image)
    if contain:
        iw, ih = image.size
        s = min(w / iw, h / ih) * 0.92
        x, y, w, h = x + (w - iw * s) / 2, y + (h - ih * s) / 2, iw * s, ih * s
    W, Hf = fig.get_size_inches()
    ax = fig.add_axes((x / W, y / Hf, w / W, h / Hf))
    ax.imshow(flat.convert("RGB"), interpolation="lanczos")
    ax.set_axis_off()
    ax.patch.set_visible(False)


def heading(fig, text, x0, x1, y):
    fig.text((x0 + x1) / 2, y, text, fontsize=FONT_PT, color=INK, ha="center", va="bottom",
             transform=fig.dpi_scale_trans)


def compose(args):
    style()
    load = lambda name: Image.open(args.panels / f"{name}.png").convert("RGBA")  # noqa: E731
    w = H * ASPECT
    big_w, big_h = 2 * w + GAP, 2 * H + GAP
    photo_w = H * PHOTO_ASPECT if args.photo else 0.0
    left = (photo_w + GAP if args.photo else 0.0) + 2 * w + GAP
    width = left + SECTION + 2 * big_w + GESTURE_GAP
    height = 3 * H + 2 * GAP + HEADING
    fig = plt.figure(figsize=(width, height))
    row_y = [2 * (H + GAP), H + GAP, 0.0]  # bottom of each row, top row first

    # Out of reach / in reach.
    x = 0.0
    if args.photo:
        photo = Image.open(args.photo).convert("RGBA")
        for y in row_y:
            cell(fig, photo, x, y, photo_w, H, contain=True)
        x += photo_w + GAP
    heading(fig, "out of reach / in reach", x, left, 3 * H + 2 * GAP + 0.06)
    for k, y in enumerate(row_y):
        cell(fig, load(f"row{k}_oor"), x, y, w, H)
        cell(fig, load(f"row{k}_ir"), x + w + GAP, y, w, H)

    # Compatibility.
    x = left + SECTION
    heading(fig, "compatibility", x, width, 3 * H + 2 * GAP + 0.06)
    for g in range(2):
        cell(fig, load(f"gesture{g}"), x, H + GAP, big_w, big_h)
        cell(fig, load(f"gesture{g}_ok"), x, 0.0, w, H)
        cell(fig, load(f"gesture{g}_no"), x + w + GAP, 0.0, w, H)
        x += big_w + GESTURE_GAP

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(args.out.with_suffix(suffix), dpi=args.dpi, facecolor=SURFACE)
    print(f"wrote {args.out.with_suffix('.png')} and .pdf, {width:.2f} x {height:.2f} in")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panels", type=Path, default=paths.BLENDER_OUT / "hero" / "panels")
    p.add_argument("--photo", type=Path, nargs="?", const=MOCK_PHOTO,
                   help="add the VR setup photo column (the mock one if no file is given)")
    p.add_argument("--out", type=Path, default=paths.BLENDER_OUT / "hero" / "hero.png")
    p.add_argument("--dpi", type=int, default=300)
    compose(p.parse_args())


if __name__ == "__main__":
    main()
