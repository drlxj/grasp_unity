#!/usr/bin/env python3
"""
The overview figure's poses (Demo 1), written out for blender/render_hero.py as plain
arrays, the way export_grasp_scenes writes the stage's.

Unlike the stage's cells, nothing here is turned into the object's frame: every pose is
as recorded, relative to the wrist in the world's axes (y up, the participant facing
+z), so an object keeps the orientation it was presented in. Each pose carries `eye`,
where the headset was at that frame, also relative to the wrist, so the figure can be
seen through the participant's eyes. Which trials, and why: core.picks.HERO_ROWS and
HERO_GESTURES.

A pose is one frame of one trial: `hand` (21, 3), the object's `obj_rot`, `obj_trans`,
and `eye` (3,).

  rows       per out-of-reach / in-reach row, one target trial: `oor` and `ir`, the pose
             at the frame each was judged
  gestures   per orientation, out of reach: `target`, the session's own object with the
             gesture made for it, and `no`, the posture frozen at a replacement object
             that did not fit

Writes <out>/hero.json and <out>/<object>.npz (each object's mesh, once).

Usage (grasping env, from visualization/):
  python core/export_hero.py [--rows <rel_path> ...] [--gestures <rel_path>:<trial> ...]
      (other rows or gestures, to compare candidates)
"""
import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402  (puts model/ on sys.path)

import dataset_utils  # noqa: E402
from core import picks  # noqa: E402
from core.export_grasp_scenes import save_mesh  # noqa: E402
from org_style import BONE_RADIUS, JOINT_RADIUS, verdict_of  # noqa: E402


@lru_cache(maxsize=None)
def session(rel_path):
    return json.loads((paths.ORG_DATASET / rel_path).read_text(encoding="utf-8"))


def eye(rel_path, index, f):
    """The headset's position at frame f, relative to the wrist, as load_trial gives poses."""
    raw = session(rel_path)[index]
    head = np.array(raw["cameraPoseWorld"]["position"][f])
    wrist = np.array(raw["gestures"]["jointsPositionWorld"][f][0])
    return dataset_utils.R_UNITY2PYTHON.numpy() @ (head - wrist)


def load(rel_path, index, sources, out_dir):
    trial = dataset_utils.load_trial(paths.ORG_DATASET / rel_path, index, sources)
    save_mesh(out_dir, trial.object_name, trial.entry)
    return trial


def at(t, rel_path, index, f):
    e = eye(rel_path, index, f)
    print(f"      frame {f}: object {np.linalg.norm(t.obj_trans[f] - e):.2f} m from the eye, "
          f"wrist {np.linalg.norm(e):.2f} m")
    return dict(object=t.object_name, verdict=str(verdict_of(t.oor_label, t.ir_label)), frame=f,
                hand=t.hand[f].round(6).tolist(), obj_rot=t.obj_rot[f].round(6).tolist(),
                obj_trans=t.obj_trans[f].round(6).tolist(), eye=e.round(6).tolist())


def row(rel_path, sources, out_dir):
    t = load(rel_path, 0, sources, out_dir)
    offset = np.linalg.norm(t.hand[t.oor_frame] - t.hand[t.ir_frame], axis=1)[1:].mean() * 100
    print(f"  row       {t.object_name:<12} {rel_path}: joints moved {offset:.2f} cm on average")
    return dict(object=t.object_name, rel_path=rel_path, offset_cm=round(float(offset), 3),
                oor=at(t, rel_path, 0, t.oor_frame), ir=at(t, rel_path, 0, t.ir_frame))


def gesture(g, sources, out_dir):
    t = load(g["session"], 0, sources, out_dir)
    no = load(g["session"], g["no"], sources, out_dir)
    print(f"  gesture   {t.object_name:<12} {g['session']}; {g['no']}: {no.object_name}, "
          f"{verdict_of(no.oor_label, no.ir_label)}")
    return dict(rel_path=g["session"], target=at(t, g["session"], 0, t.oor_frame),
                no=dict(at(no, g["session"], g["no"], no.oor_frame), trial=g["no"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=paths.BLENDER_OUT / "scenes_hero")
    p.add_argument("--rows", nargs="+", default=list(picks.HERO_ROWS))
    p.add_argument("--gestures", nargs="+", metavar="REL_PATH:NO",
                   help="other gestures, each a session and its replacement trial")
    args = p.parse_args()
    gestures = picks.HERO_GESTURES if not args.gestures else \
        [dict(session=g.rsplit(":", 1)[0], no=int(g.rsplit(":", 1)[1])) for g in args.gestures]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sources = dataset_utils.load_object_sources()
    scene = dict(joint_radius=JOINT_RADIUS, bone_radius=BONE_RADIUS, skeleton=dataset_utils.HAND_SKELETON_LINES,
                 rows=[row(r, sources, args.out_dir) for r in args.rows],
                 gestures=[gesture(g, sources, args.out_dir) for g in gestures])
    (args.out_dir / "hero.json").write_text(json.dumps(scene), encoding="utf-8")
    print(f"wrote {args.out_dir / 'hero.json'}")


if __name__ == "__main__":
    main()
