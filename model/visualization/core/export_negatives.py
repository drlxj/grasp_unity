#!/usr/bin/env python3
"""
The negatives close-ups' poses (Demo 3), written out for blender/negative_clips.py: one
session's frozen posture and the objects it met, each seen through the participant's
eyes, from the trial's out-of-reach frame to its in-reach one.

The session and its trials are core.picks.SWAPS[0]: clip 0 the posture's own object, as
the reference, then the replacements turned down at a distance and failed in reach (the
one accepted both times is left out: the close-ups show the negatives).

Within a trial everything is placed relative to one fixed point, the wrist at the
out-of-reach frame, in the world's axes (y up, the participant facing +z), so a hand
that reaches out moves. Per clip:

  eye                 where the headset was at the out-of-reach frame
  hand_oor, obj_oor   the gesture and the object (rot, trans) as judged at a distance
  hand_ir, obj_ir     the same as judged within reach; null if never brought there
  verdict, oor_label, ir_label

and the marks' font, `mark_font`.

The recording has the object jump from out of reach to within reach between two
frames: the move between the two poses is the renderer's.

Writes <out>/negatives.json and <out>/<object>.npz (each object's mesh, once).

Usage (grasping env, from visualization/):
  python core/export_negatives.py [--out-dir <dir>]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402  (puts model/ on sys.path)

import dataset_utils  # noqa: E402
from core import picks  # noqa: E402
from core.export_hero import eye, load, session  # noqa: E402
from org_style import BONE_RADIUS, JOINT_RADIUS, font_path, verdict_of  # noqa: E402

R = dataset_utils.R_UNITY2PYTHON.numpy()


def clip(rel_path, index, sources, out_dir):
    t = load(rel_path, index, sources, out_dir)
    raw = session(rel_path)[index]
    wrist = lambda f: np.array(raw["gestures"]["jointsPositionWorld"][f][0])  # noqa: E731
    origin = wrist(t.oor_frame)

    def at(f):
        shift = R @ (wrist(f) - origin)  # this frame's wrist from the fixed one
        return (t.hand[f] + shift).round(6).tolist(), dict(rot=t.obj_rot[f].round(6).tolist(),
                                                           trans=(t.obj_trans[f] + shift).round(6).tolist())

    hand_oor, obj_oor = at(t.oor_frame)
    hand_ir, obj_ir = at(t.ir_frame) if t.ir_frame is not None else (None, None)
    e = eye(rel_path, index, t.oor_frame)
    verdict = str(verdict_of(t.oor_label, t.ir_label))
    print(f"  {index}: {t.object_name:<12} {verdict:<18} {np.linalg.norm(np.array(obj_oor['trans']) - e):.2f} m"
          + (f" -> {np.linalg.norm(np.array(obj_ir['trans']) - e):.2f} m" if obj_ir else ", never in reach"))
    return dict(trial=index, object=t.object_name, verdict=verdict, oor_label=int(t.oor_label),
                ir_label=int(t.ir_label), eye=e.round(6).tolist(),
                hand_oor=hand_oor, obj_oor=obj_oor, hand_ir=hand_ir, obj_ir=obj_ir)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=paths.BLENDER_OUT / "scenes_negatives")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sources = dataset_utils.load_object_sources()
    swap = picks.SWAPS[0]
    trials = [0] + [swap["trials"][k] for k in ("oor_no", "oor_yes_ir_no")]
    print(swap["rel_path"])
    scene = dict(joint_radius=JOINT_RADIUS, bone_radius=BONE_RADIUS, skeleton=dataset_utils.HAND_SKELETON_LINES,
                 mark_font=font_path(), rel_path=swap["rel_path"],
                 clips=[clip(swap["rel_path"], i, sources, args.out_dir) for i in trials])
    (args.out_dir / "negatives.json").write_text(json.dumps(scene), encoding="utf-8")
    print(f"wrote {args.out_dir / 'negatives.json'}")


if __name__ == "__main__":
    main()
