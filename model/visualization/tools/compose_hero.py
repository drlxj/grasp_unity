#!/usr/bin/env python3
"""
The overview figure (Demo 1), laid out from blender/render_hero.py's panels with its
labels: one row, read left to right in the order the data was collected.

  collection     the VR setup photo, the gesture out of reach, -> the grasp in reach
                 with its contact colouring
  compatibility  the mug in two orientations and the gesture made for each (A, B), then
                 gesture B held fixed and the object swapped: one accepted, one not

Labels are noun phrases under each panel, the marks in them, never on the renders; an
object's verdict colour is the one its mark carries.

Usage (grasping env, from visualization/):
  python tools/compose_hero.py --panels <render dir> [--ir <other ir.png>] [--photo <png>]
         [--out <hero.png>]
writes the PNG and a PDF beside it.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402
from org_style import CHECK, CROSS, GRID, INK, INK_SOFT, SURFACE, VERDICT_HEX, style  # noqa: E402

PHOTO = Path(r"E:\PythonCodes\Materials\MOCK_image.png")  # a stand-in until the real photo is in

# Inches. A panel is H tall and ASPECT * H wide; the fork's two are square, stacked
# beside b in the height of b and its label.
H, ASPECT = 1.2, 0.8
GAP = 0.07         # between panels that belong together
ARROW = 0.34       # out of reach -> in reach
SECTION = 0.36     # collection | compatibility
FORK = 0.72        # b -> the fork's panels, room for its label
FORK_LABEL = 0.78  # beside each fork panel
LABEL = 0.34       # under the panels
TOP = 0.04
FONT_PT, SMALL_PT = 7.0, 6.0
FLOOR_HAZE = 6     # alpha levels taken off every panel (panel())
GROUP = "#f1f1ef"  # behind a and b, the one object in two orientations


def segments(fig, x, y, parts, size, ha="center", **kw):
    """
    One line of text in several colours, as [(text, colour)], at inches (x, y): centred
    on x, or starting at x with ha="left".
    """
    renderer = fig.canvas.get_renderer()
    texts = [fig.text(0, y, t, color=c, fontsize=size, ha="left", va="top", transform=fig.dpi_scale_trans, **kw)
             for t, c in parts]
    widths = [t.get_window_extent(renderer).width / fig.dpi for t in texts]
    left = x - sum(widths) / 2 if ha == "center" else x
    for t, w in zip(texts, widths):
        t.set_x(left)
        left += w
    return texts


def panel(fig, image, x, y, w, h, contain=False, under=SURFACE):
    """
    An image filling the box at inches (x, y) bottom left, or fit inside it with
    `contain`. A transparent render is laid on `under`, the colour it sits on, first:
    matplotlib resampling the alpha itself leaves a faint box round the panel.
    """
    rgba = np.asarray(image).copy()
    # The shadow catcher darkens its whole floor by a level or two, the world's light
    # blocked by the objects however far off; lifted, it would show as the panel's edge.
    alpha = rgba[..., 3].astype(float)
    rgba[..., 3] = np.clip((alpha - FLOOR_HAZE) * 255 / (255 - FLOOR_HAZE), 0, 255).round().astype(np.uint8)
    flat = Image.new("RGBA", image.size, under)
    flat.alpha_composite(Image.fromarray(rgba))
    image = flat.convert("RGB")
    W, Hf = fig.get_size_inches()
    if contain:
        iw, ih = image.size
        scale = min(w / iw, h / ih)
        x, y, w, h = x + (w - iw * scale) / 2, y + (h - ih * scale) / 2, iw * scale, ih * scale
    ax = fig.add_axes((x / W, y / Hf, w / W, h / Hf))
    ax.imshow(image, interpolation="lanczos")
    ax.set_axis_off()
    ax.patch.set_visible(False)  # the axes' own page-coloured background would box the panel in
    return ax


def box(fig, x, y, w, h, **kw):
    # Under the panels: a figure's own artists are drawn over its axes unless told otherwise.
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                  transform=fig.dpi_scale_trans, zorder=-1, **kw))


def arrow(fig, a, b, **kw):
    fig.add_artist(FancyArrowPatch(a, b, transform=fig.dpi_scale_trans, arrowstyle="-|>", mutation_scale=7,
                                   color=INK_SOFT, linewidth=0.8, shrinkA=0, shrinkB=0, **kw))


def compose(args):
    style()
    load = lambda name: Image.open(args.panels / f"{name}.png").convert("RGBA")  # noqa: E731
    w = H * ASPECT
    q = (H + LABEL - TOP - GAP) / 2
    xs = {}
    x = 0.0
    for name, step in (("photo", w + GAP), ("oor", w + ARROW), ("ir", w + SECTION), ("a", w + GAP),
                       ("b", w + FORK), ("fork", q + FORK_LABEL)):
        xs[name] = x
        x += step
    width, height = x, TOP + H + LABEL
    fig = plt.figure(figsize=(width, height))
    y0 = LABEL  # panels' bottom
    below = y0 - 0.05

    # Collection.
    box(fig, xs["photo"], y0, w, H, facecolor=GRID, edgecolor="none")
    panel(fig, Image.open(args.photo).convert("RGBA"), xs["photo"], y0, w, H, contain=True, under=GRID)
    segments(fig, xs["photo"] + 0.04, y0 + H - 0.04, [("VR Setup", INK)], SMALL_PT, ha="left")
    segments(fig, xs["photo"] + 0.04, y0 + H - 0.04 - SMALL_PT / 72 * 1.25,
             [("(Quest 2 Hand Tracking)", INK_SOFT)], SMALL_PT, ha="left")
    panel(fig, load("oor"), xs["oor"], y0, w, H)
    panel(fig, Image.open(args.ir).convert("RGBA") if args.ir else load("ir"), xs["ir"], y0, w, H)
    arrow(fig, (xs["oor"] + w + 0.05, y0 + H / 2), (xs["ir"] - 0.05, y0 + H / 2))
    for name, lines in (("oor", ["Out-of-Reach (OOR) Grasp", "~1.5 m away, virtual object"]),
                        ("ir", ["In-Reach (IR)", "Contact Reference"])):
        segments(fig, xs[name] + w / 2, below, [(lines[0], INK)], FONT_PT)
        segments(fig, xs[name] + w / 2, below - FONT_PT / 72 * 1.3, [(lines[1], INK_SOFT if name == "oor" else INK)],
                 SMALL_PT if name == "oor" else FONT_PT)

    # Compatibility: a and b grouped, then the fork from b.
    fig.add_artist(plt.Line2D([xs["a"] - SECTION / 2] * 2, [0.06, y0 + H], color=GRID, linewidth=0.8,
                              transform=fig.dpi_scale_trans))
    box(fig, xs["a"] - 0.03, 0.03, 2 * w + GAP + 0.06, H + LABEL - 0.03, facecolor=GROUP, edgecolor="none")
    blue = VERDICT_HEX["compatible"]
    for name, n, g in (("a", 1, "A"), ("b", 2, "B")):
        panel(fig, load(name), xs[name], y0, w, H, under=GROUP)
        segments(fig, xs[name] + w / 2, below, [(f"Orientation {n}", INK)], FONT_PT)
        segments(fig, xs[name] + w / 2, below - FONT_PT / 72 * 1.3,
                 [(f"\u2192 Gesture {g} ", INK), (CHECK, blue)], FONT_PT)

    stem = (xs["b"] + w + 0.03, y0 + H / 2)
    branch = (xs["fork"] - 0.17, stem[1])
    fig.add_artist(plt.Line2D([stem[0], branch[0]], [stem[1]] * 2, color=INK_SOFT, linewidth=0.8,
                              transform=fig.dpi_scale_trans))
    for (name, mark, verdict, lines), top in zip(
            (("crackerbox", CHECK, "compatible", ["Cracker box", "(Compatible)"]),
             ("stapler", CROSS, "incompatible", ["Stapler", "(Incompatible)"])),
            (y0 + H, y0 + H - q - GAP)):
        bottom = top - q
        panel(fig, load(name), xs["fork"], bottom, q, q)
        arrow(fig, branch, (xs["fork"] - 0.03, bottom + q / 2))
        mid = bottom + q / 2 + FONT_PT / 72 * 0.9
        segments(fig, xs["fork"] + q + 0.03, mid, [(f"{mark} ", VERDICT_HEX[verdict]), (lines[0], INK)], FONT_PT,
                 ha="left")
        segments(fig, xs["fork"] + q + 0.03, mid - FONT_PT / 72 * 1.3, [(lines[1], INK_SOFT)], SMALL_PT, ha="left")
    for i, line in enumerate(("Fix Gesture B,", "Swap Objects")):
        segments(fig, (stem[0] + branch[0]) / 2 - 0.04, stem[1] + 0.07 - i * SMALL_PT / 72 * 1.25 + 2 * SMALL_PT / 72,
                 [(line, INK_SOFT)], SMALL_PT)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(args.out.with_suffix(suffix), dpi=args.dpi, facecolor=SURFACE)
    print(f"wrote {args.out.with_suffix('.png')} and .pdf, {width:.2f} x {height:.2f} in")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panels", type=Path, default=paths.BLENDER_OUT / "hero" / "panels")
    p.add_argument("--ir", type=Path, help="another render of the in-reach panel, e.g. with --overlay")
    p.add_argument("--photo", type=Path, default=PHOTO)
    p.add_argument("--out", type=Path, default=paths.BLENDER_OUT / "hero" / "hero.png")
    p.add_argument("--dpi", type=int, default=300)
    compose(p.parse_args())


if __name__ == "__main__":
    main()
