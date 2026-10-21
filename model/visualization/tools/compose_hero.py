#!/usr/bin/env python3
"""
The overview figure (Demo 1), laid out from blender/render_hero.py's panels: one mug,
every cell seen through the participant's eyes from the same camera.

  Out-of-reach / In-reach   the gesture with the mug out of reach, beside the grasp with
                            the mug in reach, its surface coloured by contact (a small bar
                            in the cell, near to far)
  Compatibility             the grasp frozen and the mug out of reach again ("Mug"); beside
                            it, the same hand and a replacement turned down at a distance
                            ("✗ <object>"), and one accepted at a distance and failed in
                            reach, out of reach and in reach side by side ("✓→✗ <object>")

The two halves are parted by a thin line; the verdict marks sit in the labels, next to
their object's name, and the objects keep their grey. The small red and amber cells
are one crop of the camera's frame, the same for all three (crop_window), so their hand
is the base's, larger: the camera, and the hand before it, stay as they are.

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
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402
from org_style import (CHECK, CONTACT_RAMP, CROSS, FONT, INK, INK_SOFT, OBJECT_HEX, SURFACE,  # noqa: E402
                       VERDICT_HEX, style)

# Inches. A big cell is S square; the red and amber cells stack beside the base, each an
# image H tall and a label band under it, the amber one also MARK_BAND above for its
# halves' marks, so the two together are as tall as the base and its label.
S = 1.55
LABEL = 0.17
MARK_BAND = 0.11
GAP = 0.02
SEP = 0.26            # between the halves, the line in its middle
TITLE = 0.22
H = (S - LABEL - MARK_BAND - GAP) / 2
FONT_PT, SMALL_PT, BAR_PT = 8.0, 7.0, 5.5
BAR = dict(w=0.42, h=0.045, right=0.08, bottom=0.12)  # the contact bar, inside the in-reach cell
NAMES = {"alarmclock": "Alarm clock", "mug": "Mug", "waterbottle": "Water bottle", "gamecontroller": "Game controller",
         "crackerbox": "Cracker box", "spherelarge": "Large sphere", "spheresmall": "Small sphere",
         "pottedmeatcan": "Potted meat can", "disklid": "Disk lid", "fryingpan": "Frying pan"}


def name(obj):
    return NAMES.get(obj, obj.capitalize())


def crop_window(images, margin=0.08):
    """
    (left, top, side) in pixels of the square frames: the square round everything drawn in
    any of `images` (same-size RGBA, or wider ones centred on that square), plus margin.
    """
    side = images[0].height
    box = np.array([side, side, 0, 0])
    for im in images:
        a = np.asarray(im)[:, :, 3] > 8
        x0 = (im.width - side) // 2
        a = a[:, x0:x0 + side]
        ys, xs = np.nonzero(a)
        box = np.array([min(box[0], xs.min()), min(box[1], ys.min()), max(box[2], xs.max()), max(box[3], ys.max())])
    half = max(box[2] - box[0], box[3] - box[1]) * (1 + margin) / 2
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = min(half, side / 2)
    cx, cy = np.clip(cx, half, side - half), np.clip(cy, half, side - half)
    return int(cx - half), int(cy - half), int(2 * half)


def cropped(image, window, aspect=1.0):
    """The window of a square frame; of a wider one, the window widened to `aspect` about its centre."""
    left, top, side = window
    left += (image.width - image.height) // 2 - round(side * (aspect - 1) / 2)
    return image.crop((left, top, left + round(side * aspect), top + side))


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
    left_w = 2 * S + GAP
    right_x = left_w + SEP
    side_x = right_x + S + GAP  # the red and amber cells
    width = side_x + 2 * H + GAP
    height = LABEL + S + TITLE
    fig = plt.figure(figsize=(width, height))
    y0 = LABEL  # the big cells' bottom
    title_y = y0 + S + TITLE / 2

    # Out-of-reach / In-reach.
    text(fig, [("Out-of-reach / In-reach", INK)], left_w / 2, title_y)
    cell(fig, load("oor"), 0.0, y0, S, S)
    cell(fig, load("ir" if args.no_heat else "ir_heat"), S + GAP, y0, S, S)
    if not args.no_heat:
        contact_bar(fig, 2 * S + GAP - BAR["right"] - BAR["w"], y0 + BAR["bottom"])

    fig.add_artist(Line2D([left_w + SEP / 2] * 2, [y0, y0 + S], transform=fig.dpi_scale_trans,
                          color=INK_SOFT, linewidth=0.5, alpha=0.6))

    # Compatibility.
    text(fig, [("Compatibility", INK)], (right_x + width) / 2, title_y)
    cell(fig, load("base"), right_x, y0, S, S)
    text(fig, [(name(poses["oor"]["object"]), INK)], right_x + S / 2, LABEL / 2)

    red, amber = poses["red"], poses["amber_far"]
    small = {n: load(n) for n in ("red", "amber_far", "amber_near")}
    window = crop_window(list(small.values()))
    red_y = y0 + S - H  # top of the column
    cell(fig, cropped(small["red"], window, 2.0), side_x, red_y, 2 * H, H)
    text(fig, [(CROSS + " ", VERDICT_HEX[red["verdict"]]), (name(red["object"]), INK)],
         side_x + H, red_y - LABEL / 2)
    amber_y = y0
    for k, (panel, mark) in enumerate((("amber_far", CHECK), ("amber_near", CROSS))):
        x = side_x + k * (H + GAP)
        cell(fig, cropped(small[panel], window), x, amber_y, H, H)
        text(fig, [(mark, VERDICT_HEX[amber["verdict"]])], x + H / 2, amber_y + H + MARK_BAND / 2, size=SMALL_PT)
    text(fig, [(f"{CHECK}→{CROSS} ", VERDICT_HEX[amber["verdict"]]), (name(amber["object"]), INK)],
         side_x + H + GAP / 2, amber_y - LABEL / 2)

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
