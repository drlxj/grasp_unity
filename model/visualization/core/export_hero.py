#!/usr/bin/env python3
"""
The overview figure's poses (Demo 1), written out for blender/render_hero.py as plain
arrays, the way export_grasp_scenes writes the stage's.

Unlike the stage's cells, nothing here is turned into the object's frame: every pose is
as recorded, relative to the wrist in the world's axes (y up, the participant facing
+z), so an object keeps the orientation it was presented in and the two sessions' mugs
differ as the participant saw them. Which trials, and why: core.picks.HERO_ROWS and
HERO_GESTURES.

  rows       per out-of-reach / in-reach row, one target trial: `hand_oor` and `hand`
             (21, 3), each relative to its own wrist, so the two meet wrist on wrist,
             and the object where it was held in reach, `obj_rot`, `obj_trans`
  gestures   per orientation, the session's target grasp (`hand`, the object in reach)
             and the posture frozen at two of its replacement objects, `ok` and `no`:
             each that trial's hand and object at the frame it was judged in reach, or,
             if it was never brought there, at the frame it was judged at a distance

Writes <out>/hero.json and <out>/<object>.npz (each object's mesh, once).

Usage (grasping env, from visualization/):
  python core/export_hero.py [--rows <rel_path> ...]   # other rows, to compare candidates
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


def load(rel_path, index, sources, out_dir):
    trial = dataset_utils.load_trial(paths.ORG_DATASET / rel_path, index, sources)
    save_mesh(out_dir, trial.object_name, trial.entry)
    return trial


def at(t, f, **extra):
    return dict(object=t.object_name, verdict=str(verdict_of(t.oor_label, t.ir_label)),
                frame=f, hand=t.hand[f].round(6).tolist(),
                obj_rot=t.obj_rot[f].round(6).tolist(), obj_trans=t.obj_trans[f].round(6).tolist(), **extra)


def row(rel_path, sources, out_dir):
    t = load(rel_path, 0, sources, out_dir)
    offset = np.linalg.norm(t.hand[t.oor_frame] - t.hand[t.ir_frame], axis=1)[1:].mean() * 100
    print(f"  row       {t.object_name:<12} {rel_path}: joints moved {offset:.2f} cm on average")
    return at(t, t.ir_frame, rel_path=rel_path, hand_oor=t.hand[t.oor_frame].round(6).tolist(),
              offset_cm=round(float(offset), 3))


def outcome(rel_path, index, sources, out_dir):
    t = load(rel_path, index, sources, out_dir)
    reached = t.ir_frame is not None
    entry = at(t, t.ir_frame if reached else t.oor_frame, trial=index, reached=reached)
    print(f"    {index}: {t.object_name:<12} {entry['verdict']:<18} "
          f"{'in reach' if reached else 'only at a distance'}, {np.linalg.norm(entry['obj_trans']):.2f} m off")
    return entry


def gesture(g, sources, out_dir):
    t = load(g["session"], 0, sources, out_dir)
    print(f"  gesture   {t.object_name:<12} {g['session']}")
    return dict(at(t, t.ir_frame, rel_path=g["session"]),
                ok=outcome(g["session"], g["ok"], sources, out_dir),
                no=outcome(g["session"], g["no"], sources, out_dir))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=paths.BLENDER_OUT / "scenes_hero")
    p.add_argument("--rows", nargs="+", default=list(picks.HERO_ROWS))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sources = dataset_utils.load_object_sources()
    scene = dict(joint_radius=JOINT_RADIUS, bone_radius=BONE_RADIUS, skeleton=dataset_utils.HAND_SKELETON_LINES,
                 rows=[row(r, sources, args.out_dir) for r in args.rows],
                 gestures=[gesture(g, sources, args.out_dir) for g in picks.HERO_GESTURES])
    (args.out_dir / "hero.json").write_text(json.dumps(scene), encoding="utf-8")
    print(f"wrote {args.out_dir / 'hero.json'}")


if __name__ == "__main__":
    main()
