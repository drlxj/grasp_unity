#!/usr/bin/env python3
"""
The overview figure (Demo 1), laid out from blender/render_hero.py's panels: one mug,
every panel seen through the participant's eyes from the same camera, the two halves
equally wide and parted by a thin line.

  Out-of-reach / In-reach   the gesture with the mug out of reach, beside the grasp with
                            the mug in reach, its surface coloured by contact (a small bar
                            in the cell, near to far)
  Compatibility             the grasp frozen, the mug in hand ("Mug"); beside it, stacked,
                            the same hand and a replacement turned down at a distance
                            ("✗ <object>"), and one accepted at a distance and failed in
                            reach, out of reach and in reach side by side ("✓→✗ <object>")

Small arrows lead from out of reach to in reach, and from the base to the red and amber
cells.

Each cell is a crop of its panel to what the panel shows (crop_box, from the boxes
render_hero writes, since the floor fills every frame), the two left ones one crop for
both, so their hand matches. The floor fades out towards a cell's edges (FEATHER), the
hand and object laid back over it as rendered without it (faded), so a cell has no edge; the camera, and the frozen hand before it,
stay as they are -- only how far each cell is enlarged differs. The verdict marks sit in
the labels, next to their object's name, and the objects keep their grey.

Usage (grasping env, from visualization/):
  python tools/compose_hero.py [--panels <render dir>] [--scenes <scenes_hero>] [--no-heat]
                               [--out <hero.png>]
writes the PNG and a PDF beside it.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402
from org_style import (CHECK, CONTACT_RAMP, CROSS, FONT, INK, INK_SOFT, OBJECT_HEX, SURFACE,  # noqa: E402
                       VERDICT_HEX, style)

# Inches. Each half is two cells of S wide with ARROW between them: on the left two
# squares; on the right the base square and, beside it, a column as wide: the red cell
# over the amber one, each SMALL_H tall with a label band under it, the amber cell split
# in two, the column as tall as the base and its label.
S = 1.55
LABEL = 0.17
GAP = 0.02
ARROW = 0.16          # between two cells an arrow joins
SEP = 0.26            # between the halves, the line in its middle
TITLE = 0.22
SMALL_H = (S - LABEL - GAP) / 2
MARGIN = 0.06         # round a cell's content, as a share of its crop
FEATHER = 0.16        # how far in from a cell's edges the floor fades, as a share of its shorter side
FONT_PT, BAR_PT = 8.0, 5.5
BAR = dict(w=0.42, h=0.045, right=0.08, bottom=0.12)  # the contact bar, inside the in-reach cell
NAMES = {"alarmclock": "Alarm clock", "mug": "Mug", "waterbottle": "Water bottle", "gamecontroller": "Game controller",
         "crackerbox": "Cracker box", "spherelarge": "Large sphere", "spheresmall": "Small sphere",
         "pottedmeatcan": "Potted meat can", "disklid": "Disk lid", "fryingpan": "Frying pan"}


def name(obj):
    return NAMES.get(obj, obj.capitalize())


def crop_box(boxes, aspect, size):
    """
    (left, top, right, bottom) in pixels: the box of the given aspect round all of
    `boxes` (each the same), plus MARGIN, kept inside a frame of `size` (w, h) -- moved in,
    or if need be shrunk about the content's centre.
    """
    b = np.array(boxes, float)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    w, h = x1 - x0, y1 - y0
    w, h = max(w, h * aspect), max(h, w / aspect)
    w, h = w * (1 + 2 * MARGIN), h * (1 + 2 * MARGIN)
    shrink = min(1.0, size[0] / w, size[1] / h)
    w, h = w * shrink, h * shrink
    cx = np.clip((x0 + x1) / 2, w / 2, size[0] - w / 2)
    cy = np.clip((y0 + y1) / 2, h / 2, size[1] - h / 2)
    return tuple(int(round(v)) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))


def faded(full, content, box):
    """
    The crop `box` of a panel with its floor fading to nothing towards the edges, and the
    hand and object (`content`, the panel rendered without the floor) laid over it whole.
    """
    full, content = full.crop(box), content.crop(box)
    w, h = full.size
    f = FEATHER * min(w, h)
    x, y = np.arange(w)[None, :], np.arange(h)[:, None]
    t = np.clip(np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y)) / f, 0.0, 1.0)
    edge = t * t * (3 - 2 * t)  # smoothstep
    rgba = np.asarray(full).astype(np.float32)
    rgba[:, :, 3] *= edge
    out = Image.fromarray(rgba.round().astype(np.uint8))
    out.alpha_composite(content)
    return out


def arrow(fig, x0, x1, y):
    """A small arrow from inches (x0, y) to (x1, y)."""
    fig.add_artist(FancyArrowPatch((x0, y), (x1, y), transform=fig.dpi_scale_trans, arrowstyle="-|>",
                                   mutation_scale=6, linewidth=0.7, color=INK_SOFT, shrinkA=0, shrinkB=0))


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


def text(fig, parts, cx, y, size=FONT_PT, va="center"):
    """[(text, colour), ...] set one after another, the whole centred on inches (cx, y)."""
    renderer = fig.canvas.get_renderer()
    pieces = [fig.text(0, y, t, fontsize=size, family=FONT, color=c, ha="left", va=va,
                       transform=fig.dpi_scale_trans) for t, c in parts]
    widths = [p.get_window_extent(renderer).width / fig.dpi for p in pieces]
    x = cx - sum(widths) / 2
    for piece, w in zip(pieces, widths):
        piece.set_x(x)
        x += w


def contact_bar(fig, x, y):
    """The contact colouring's key, near (left) to far (right), at inches (x, y) bottom left."""
    W, Hf = fig.get_size_inches()
    ax = fig.add_axes((x / W, y / Hf, BAR["w"] / W, BAR["h"] / Hf))
    ramp = LinearSegmentedColormap.from_list("contact", [*CONTACT_RAMP[::-1], OBJECT_HEX])
    ax.imshow(np.linspace(0, 1, 256)[None], cmap=ramp, aspect="auto", interpolation="bilinear")
    ax.set_axis_off()
    for label, ha, at in (("near", "left", x), ("far", "right", x + BAR["w"])):
        fig.text(at, y - 0.015, label, fontsize=BAR_PT, family=FONT, color=INK_SOFT, ha=ha, va="top",
                 transform=fig.dpi_scale_trans)


def compose(args):
    style()
    load = lambda n: Image.open(args.panels / f"{n}.png").convert("RGBA")  # noqa: E731
    poses = json.loads((args.scenes / "hero.json").read_text(encoding="utf-8"))["poses"]
    boxes = json.loads((args.panels / "boxes.json").read_text(encoding="utf-8"))
    half = 2 * S + ARROW
    right_x = half + SEP
    side_x = right_x + S + ARROW
    width = right_x + half
    height = LABEL + S + TITLE
    fig = plt.figure(figsize=(width, height))
    y0 = LABEL  # the big cells' bottom
    title_y = y0 + S + TITLE / 2
    pad = 0.03  # between an arrow's ends and the cells

    # Out-of-reach / In-reach: one crop for both, so the hand matches.
    text(fig, [("Out-of-reach / In-reach", INK)], half / 2, title_y)
    ir = "ir" if args.no_heat else "ir_heat"
    box = crop_box([boxes["oor"], boxes[ir]], 1.0, load("oor").size)
    for k, panel in enumerate(("oor", ir)):
        cell(fig, faded(load(panel), load(f"{panel}_content"), box), k * (S + ARROW), y0, S, S)
    arrow(fig, S + pad, S + ARROW - pad, y0 + S / 2)
    if not args.no_heat:
        contact_bar(fig, half - BAR["right"] - BAR["w"], y0 + BAR["bottom"])

    fig.add_artist(Line2D([half + SEP / 2] * 2, [y0, y0 + S], transform=fig.dpi_scale_trans,
                          color=INK_SOFT, linewidth=0.5, alpha=0.6))

    # Compatibility: each cell its own crop.
    text(fig, [("Compatibility", INK)], right_x + half / 2, title_y)
    red, amber = poses["red"], poses["amber_far"]

    def put(panel, x, y, w, h):
        im = load(panel)
        cell(fig, faded(im, load(f"{panel}_content"), crop_box([boxes[panel]], w / h, im.size)), x, y, w, h)

    put("ir", right_x, y0, S, S)
    text(fig, [(name(poses["ir"]["object"]), INK)], right_x + S / 2, LABEL / 2)
    red_y = y0 + S - SMALL_H
    put("red", side_x, red_y, S, SMALL_H)
    text(fig, [(CROSS + " ", VERDICT_HEX[red["verdict"]]), (name(red["object"]), INK)],
         side_x + S / 2, red_y - LABEL / 2)
    w = (S - GAP) / 2
    for k, panel in enumerate(("amber_far", "amber_near")):
        put(panel, side_x + k * (w + GAP), y0, w, SMALL_H)
    text(fig, [(f"{CHECK}→{CROSS} ", VERDICT_HEX[amber["verdict"]]), (name(amber["object"]), INK)],
         side_x + S / 2, LABEL / 2)
    for y in (red_y + SMALL_H / 2, y0 + SMALL_H / 2):
        arrow(fig, right_x + S + pad, side_x - pad, y)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(args.out.with_suffix(suffix), dpi=args.dpi, facecolor=SURFACE)
    print(f"wrote {args.out.with_suffix('.png')} and .pdf, {width:.2f} x {height:.2f} in")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panels", type=Path, default=paths.BLENDER_OUT / "hero" / "panels")
    p.add_argument("--scenes", type=Path, default=paths.BLENDER_OUT / "scenes_hero",
                   help="the export the panels were rendered from, for the objects and verdicts")
    p.add_argument("--no-heat", action="store_true", help="the in-reach mug plain grey, no contact bar")
    p.add_argument("--out", type=Path, default=paths.BLENDER_OUT / "hero" / "hero.png")
    p.add_argument("--dpi", type=int, default=300)
    compose(p.parse_args())


if __name__ == "__main__":
    main()
