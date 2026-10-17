#!/usr/bin/env python3
"""
The lineup beside the overview video (Demo 2): one object and every participant's grasp
of it, for blender/render_lineup.py to render one image each and tools/lineup_page.py to
play in turn.

One grasp per participant, the session that showed the object in its default
orientation -- the one every participant saw -- so the object is the same in every
image and only the hand changes. As the overview video's stage has them
(export_grasp_scenes --frame participant): as recorded, in the world's axes (y up, the
participant facing +z), centred on the object. Per grasp, as a stage cell, `hand`,
`hand_oor`, `obj_rot`, `obj_trans`, and `eye`, where the headset was at the in-reach
frame.

Writes <out>/lineup.json and <out>/<object>.npz.

Usage (grasping env, from visualization/):
  python core/export_lineup.py [--object wineglass] [--out-dir <dir>]
"""
import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402  (puts model/ on sys.path)

import dataset_utils  # noqa: E402
from core import grasps, picks  # noqa: E402
from core.export_grasp_scenes import cell, save_mesh  # noqa: E402
from core.export_hero import eye  # noqa: E402
from org_style import BONE_RADIUS, JOINT_RADIUS  # noqa: E402

PALM = [0, 5, 9, 13, 17]  # bl_hand.PALM


def palm_aligned(hand, onto):
    """bl_hand.palm_aligned, for the spread below."""
    p, q = hand[PALM], onto[PALM]
    pc, qc = p.mean(axis=0), q.mean(axis=0)
    u, _, vt = np.linalg.svd((p - pc).T @ (q - qc))
    rot = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return (hand - pc) @ rot.T + qc


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--object", default=picks.LINEUP_OBJECT)
    p.add_argument("--out-dir", type=Path, help="default: <outputs>/blender/scenes_lineup_<object>")
    args = p.parse_args()
    out_dir = args.out_dir or paths.BLENDER_OUT / f"scenes_lineup_{args.object}"
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = dataset_utils.load_object_sources()

    every = grasps.object_grasps(args.object, sources, "participant")
    chosen = {}
    for g in every:
        if abs(g["yaw"]) < grasps.DEFAULT_TOLERANCE_DEG:
            chosen.setdefault(g["subject"], g)
    cells = []
    for subject in sorted(chosen, key=lambda s: int(re.sub(r"\D", "", s))):
        g = chosen[subject]
        t = g["trial"]
        rel_path = Path(g["path"]).relative_to(paths.ORG_DATASET).as_posix()
        centre = grasps.object_centre(t, t.ir_frame)
        cells.append(cell(g, g["still"], eye=(eye(rel_path, 0, t.ir_frame) - centre).round(6).tolist()))
    save_mesh(out_dir, args.object, every[0]["trial"].entry)

    flex = [palm_aligned(np.array(c["hand_oor"]), np.array(c["hand"])) for c in cells]
    spread = np.mean([np.linalg.norm(a - b, axis=1).mean() * 100 for a, b in itertools.combinations(flex, 2)])
    print(f"{args.object}: {len(cells)} participants at the default orientation; "
          f"their gestures {spread:.2f} cm apart on average, joint for joint")
    scene = dict(object=args.object, joint_radius=JOINT_RADIUS, bone_radius=BONE_RADIUS,
                 skeleton=dataset_utils.HAND_SKELETON_LINES, cells=cells)
    (out_dir / "lineup.json").write_text(json.dumps(scene), encoding="utf-8")
    print(f"wrote {out_dir / 'lineup.json'}")


if __name__ == "__main__":
    main()
