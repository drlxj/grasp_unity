"""
The lineup beside the overview video (Demo 2): one image per participant of one object
and their grasp of it, from core/export_lineup.py, all from one camera so that only the
hand changes between them.

Runs inside Blender:
  blender -b --factory-startup --python render_lineup.py -- --scenes <scenes_lineup_<object>>
          --out <dir> [--size 900] [--samples 64] [--only 0 5]
writes <dir>/<index>_<subject>.png, square, opaque on the page colour.

Each hand is drawn as the overview video's stage draws it (render_grasps --pose flex):
the in-reach palm with the out-of-reach gesture's bend of the fingers, round the object
solid. Seen through the eyes, it is lit as the other first-person demos are
(render_hero's key light and occlusion), with no floor.

The camera is a participant's eyes: where the headsets were at the in-reach frame,
averaged over everyone, upright, framing every hand and the object at once.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bl_common import (Y_UP_TO_Z_UP, add_object, look_at, material, new_camera, page_world,  # noqa: E402
                       script_args, world_verts)
from bl_hand import add_skeleton, palm_aligned, skeleton_points  # noqa: E402
from org_style import BONE_HEX, JOINT_HEX, OBJECT_HEX  # noqa: E402
from render_hero import LIGHTINGS, add_lights, fresh_scene, from_eye, occluded  # noqa: E402

FILL = 0.85


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--size", type=int, default=900)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--only", nargs="+", type=int, help="render only these participants (0-based)")
    args = script_args(p)
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((args.scenes / "lineup.json").read_text(encoding="utf-8"))
    cells = spec["cells"]
    hands = [palm_aligned(c["hand_oor"], c["hand"]) for c in cells]
    eye = np.array(Y_UP_TO_Z_UP) @ np.mean([c["eye"] for c in cells], axis=0)

    for i, (c, hand) in enumerate(zip(cells, hands)):
        if args.only and i not in args.only:
            continue
        scene = fresh_scene(args.samples)
        page_world(scene)
        obj = add_object(args.scenes / f"{spec['object']}.npz", c["obj_rot"], c["obj_trans"],
                         occluded(material("Object", OBJECT_HEX, 0.55, 0.3), LIGHTINGS["key"]["ao"]))
        add_skeleton(hand, spec["skeleton"], spec["joint_radius"], spec["bone_radius"],
                     material("Joint", JOINT_HEX, 0.3), material("Bone", BONE_HEX, 0.35))
        bpy.context.view_layer.update()
        points = np.vstack([world_verts(obj)] + [skeleton_points(h, spec["skeleton"]) for h in hands])
        target, fov = from_eye(points, eye, 1.0, FILL)
        look_at(new_camera(scene, fov), Vector(eye), target)
        add_lights(LIGHTINGS["key"])
        scene.render.resolution_x = scene.render.resolution_y = args.size
        scene.render.filepath = str(args.out / f"{i:02d}_{c['subject']}.png")
        bpy.ops.render.render(write_still=True)
        print(f"LINEUP {i} {c['subject']} -> {scene.render.filepath}", flush=True)


if __name__ == "__main__":
    main()
