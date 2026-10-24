#!/usr/bin/env python3
"""
The negatives close-ups' poses (Demo 3), written out for blender/negative_clips.py: for
each of core.picks.NEGATIVES, a mug posture as it was frozen and shown a replacement it
turned down at a distance, seen through the participant's eyes, with that session's own
mug before it as the positive it was formed for.

Each clip at the replacement trial's out-of-reach frame, relative to the wrist there, in
the world's axes (y up, the participant facing +z):

  eye           where the headset was
  hand          the frozen posture (21, 3)
  obj           the replacement (rot, trans), as presented
  mug           the session's mug (rot, trans): turned as it was presented in trial 0,
                standing where the replacement stands, so the one takes the other's place
  object, trial, verdict

and the marks' font, `mark_font`.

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
from core.export_hero import eye, load  # noqa: E402
from org_style import BONE_RADIUS, JOINT_RADIUS, font_path, verdict_of  # noqa: E402


def clip(rel_path, index, sources, out_dir):
    t = load(rel_path, index, sources, out_dir)
    mug = load(rel_path, 0, sources, out_dir)
    f = t.oor_frame
    e = eye(rel_path, index, f)
    verdict = str(verdict_of(t.oor_label, t.ir_label))
    if verdict != "incompatible":
        sys.exit(f"{rel_path} trial {index} ({t.object_name}) is {verdict}, not turned down at a distance")
    trans = t.obj_trans[f].round(6).tolist()
    print(f"  {rel_path} {index}: {t.object_name:<12} {np.linalg.norm(t.obj_trans[f] - e):.2f} m from the eye")
    return dict(trial=index, object=t.object_name, verdict=verdict, eye=e.round(6).tolist(),
                hand=t.hand[f].round(6).tolist(), obj=dict(rot=t.obj_rot[f].round(6).tolist(), trans=trans),
                mug=dict(object=mug.object_name, rot=mug.obj_rot[mug.oor_frame].round(6).tolist(), trans=trans))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=paths.BLENDER_OUT / "scenes_negatives")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sources = dataset_utils.load_object_sources()
    scene = dict(joint_radius=JOINT_RADIUS, bone_radius=BONE_RADIUS, skeleton=dataset_utils.HAND_SKELETON_LINES,
                 mark_font=font_path(),
                 clips=[clip(n["rel_path"], n["trial"], sources, args.out_dir) for n in picks.NEGATIVES])
    (args.out_dir / "negatives.json").write_text(json.dumps(scene), encoding="utf-8")
    print(f"wrote {args.out_dir / 'negatives.json'}")


if __name__ == "__main__":
    main()
