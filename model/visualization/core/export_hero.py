#!/usr/bin/env python3
"""
The overview figure's poses (Demo 1), written out for blender/render_hero.py as plain
arrays, the way export_grasp_scenes writes the stage's.

Unlike the stage's cells, nothing here is turned into the object's frame: every pose is
as recorded, relative to the wrist in the world's axes (y up, the participant facing
+z), so the mug keeps the orientation it was presented in and two sessions' mugs differ
as the participant saw them. Which trials, and why: core.picks.HERO.

Each pose is one frame of one trial: `hand` (21, 3), the object's `obj_rot` and
`obj_trans`, and its verdict.

  oor          the session's own mug out of reach, and the gesture made at it
  ir           the same trial in reach: the mug at the hand, the grasp refined
  a, b         the in-reach grasp of the mug in orientation 1 (picks.HERO
               orientation_a) and 2 (the session's own: b is ir again)
  <object>     each fork object of the session (picks.HERO fork) with the posture
               frozen at it: in reach if it was brought there, else the frame it was
               judged at, at its pose then (far off)

Writes <out>/hero.json and <out>/<object>.npz (each object's mesh, once).

Usage (grasping env, from visualization/):
  python core/export_hero.py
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
from core.export_grasp_scenes import save_mesh  # noqa: E402
from org_style import BONE_RADIUS, JOINT_RADIUS, verdict_of  # noqa: E402


def pose(rel_path, index, phase, sources, out_dir):
    """One frame of a trial, `phase` "oor" or "ir" (falling back to "oor" if never in reach)."""
    trial = dataset_utils.load_trial(paths.ORG_DATASET / rel_path, index, sources)
    if phase == "ir" and trial.ir_frame is None:
        phase = "oor"
    f = trial.ir_frame if phase == "ir" else trial.oor_frame
    save_mesh(out_dir, trial.object_name, trial.entry)
    return dict(rel_path=rel_path, trial=index, phase=phase, frame=f, object=trial.object_name,
                verdict=str(verdict_of(trial.oor_label, trial.ir_label)),
                hand=trial.hand[f].round(6).tolist(),
                obj_rot=trial.obj_rot[f].round(6).tolist(), obj_trans=trial.obj_trans[f].round(6).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=paths.BLENDER_OUT / "scenes_hero")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sources = dataset_utils.load_object_sources()
    session, hero = picks.HERO["session"], picks.HERO
    poses = dict(oor=pose(session, 0, "oor", sources, args.out_dir),
                 ir=pose(session, 0, "ir", sources, args.out_dir),
                 a=pose(hero["orientation_a"], 0, "ir", sources, args.out_dir))
    poses["b"] = poses["ir"]
    for name, index in hero["fork"].items():
        poses[name] = pose(session, index, "ir", sources, args.out_dir)
    for name, ps in poses.items():
        centre = np.asarray(ps["obj_trans"])
        print(f"  {name:<11} {ps['object']:<11} {ps['verdict']:<18} {ps['phase']} frame {ps['frame']:>4}, "
              f"object {np.linalg.norm(centre):.2f} m from the wrist")
    scene = dict(joint_radius=JOINT_RADIUS, bone_radius=BONE_RADIUS,
                 skeleton=dataset_utils.HAND_SKELETON_LINES, poses=poses)
    (args.out_dir / "hero.json").write_text(json.dumps(scene), encoding="utf-8")
    print(f"wrote {args.out_dir / 'hero.json'}")


if __name__ == "__main__":
    main()
