#!/usr/bin/env python3
"""
The overview figure's poses (Demo 1), written out for blender/render_hero.py as plain
arrays: one mug session (core.picks.HERO), every pose relative to where the headset was
at its own frame, in the world's axes (y up, the participant facing +z), so that one
camera standing at the origin is the participant's eyes for all of them.

  oor          the session's own trial out of reach: the gesture and the mug
  ir           the same trial in reach: the grasp and the mug
  red          a replacement turned down at a distance: the object as presented
  amber_far    a replacement accepted at a distance: the object as presented ...
  amber_near   ... and as it was held in reach, where it failed

Each a dict of `object`, `obj_rot`, `obj_trans`, `verdict`, and for oor and ir the
`hand` (21, 3). The figure draws ir's hand in every compatibility cell: the posture
frozen once the mug was grasped.

Writes <out>/hero.json and <out>/<object>.npz (each object's mesh, once).

Usage (grasping env, from visualization/):
  python core/export_hero.py [--session <rel_path> --red <trial> --amber <trial>] [--out-dir <dir>]
"""
import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402  (puts model/ on sys.path)

import dataset_utils  # noqa: E402
from core import picks  # noqa: E402
from core.export_grasp_scenes import save_mesh  # noqa: E402
from org_style import BONE_RADIUS, JOINT_RADIUS, font_path, verdict_of  # noqa: E402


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


def pose(rel_path, index, which, sources, out_dir, hand=False):
    """Trial `index` at its out-of-reach ("oor") or in-reach ("ir") frame, from the eye."""
    t = load(rel_path, index, sources, out_dir)
    f = t.oor_frame if which == "oor" else t.ir_frame
    e = eye(rel_path, index, f)
    out = dict(object=t.object_name, verdict=str(verdict_of(t.oor_label, t.ir_label)), trial=index, frame=f,
               obj_rot=t.obj_rot[f].round(6).tolist(), obj_trans=(t.obj_trans[f] - e).round(6).tolist())
    if hand:
        out["hand"] = (t.hand[f] - e).round(6).tolist()
    print(f"  {index} {which:<3} {t.object_name:<12} {out['verdict']:<18} "
          f"{np.linalg.norm(out['obj_trans']):.2f} m from the eye" + (f", wrist {np.linalg.norm(e):.2f} m" if hand else ""))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=paths.BLENDER_OUT / "scenes_hero")
    p.add_argument("--session", default=picks.HERO["session"])
    p.add_argument("--red", type=int, default=picks.HERO["red"])
    p.add_argument("--amber", type=int, default=picks.HERO["amber"])
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sources = dataset_utils.load_object_sources()
    rel, out = args.session, args.out_dir
    print(rel)
    poses = dict(oor=pose(rel, 0, "oor", sources, out, hand=True), ir=pose(rel, 0, "ir", sources, out, hand=True),
                 red=pose(rel, args.red, "oor", sources, out), amber_far=pose(rel, args.amber, "oor", sources, out),
                 amber_near=pose(rel, args.amber, "ir", sources, out))
    for key, verdict in (("red", "incompatible"), ("amber_far", "wrong orientation")):
        if poses[key]["verdict"] != verdict:
            sys.exit(f"--{key.split('_')[0]} {poses[key]['trial']} is {poses[key]['verdict']}, not {verdict}")
    scene = dict(joint_radius=JOINT_RADIUS, bone_radius=BONE_RADIUS, skeleton=dataset_utils.HAND_SKELETON_LINES,
                 mark_font=font_path(), session=rel, poses=poses)
    (out / "hero.json").write_text(json.dumps(scene), encoding="utf-8")
    print(f"wrote {out / 'hero.json'}")


if __name__ == "__main__":
    main()
