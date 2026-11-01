"""
The negatives (Demo 3): a mug posture and an object it turned down at a distance, one
image per object, each seen through the participant's eyes (core/export_negatives.py,
its order: a shape with nothing of a mug's, a mug's handle turned away, a look-alike).
tools/compose_negatives.py lays them out with their labels.

Runs inside Blender:
  blender -b --factory-startup --python render_negatives.py -- --scenes <scenes_negatives>
          --out <dir> [--size 1000] [--samples 128]
writes <dir>/<index>_<object>.png, square, opaque on the page colour.

The hand is frozen in its posture, the object where it was presented, brought along the
line of sight to render_hero.FAR_M from the eye. The camera stands where the headset
was, upright, framing the two. The object keeps its grey: the label carries the verdict.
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
from bl_hand import add_skeleton, skeleton_points  # noqa: E402
from org_style import BONE_HEX, JOINT_HEX, OBJECT_HEX  # noqa: E402
from render_hero import FAR_M, LIGHTINGS, add_lights, fresh_scene, from_eye, occluded  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--size", type=int, default=1000)
    p.add_argument("--samples", type=int, default=128)
    args = script_args(p)
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((args.scenes / "negatives.json").read_text(encoding="utf-8"))

    for i, c in enumerate(spec["clips"]):
        scene = fresh_scene(args.samples)
        page_world(scene)
        eye = np.array(c["eye"])
        off = np.array(c["obj"]["trans"]) - eye
        obj = add_object(args.scenes / f"{c['object']}.npz", c["obj"]["rot"], eye + off / np.linalg.norm(off) * FAR_M,
                         occluded(material("Object", OBJECT_HEX, 0.55, 0.3), LIGHTINGS["key"]["ao"]))
        add_skeleton(c["hand"], spec["skeleton"], spec["joint_radius"], spec["bone_radius"],
                     material("Joint", JOINT_HEX, 0.3), material("Bone", BONE_HEX, 0.35))
        bpy.context.view_layer.update()
        points = np.vstack([world_verts(obj), skeleton_points(c["hand"], spec["skeleton"])])
        eye_b = np.array(Y_UP_TO_Z_UP) @ eye
        target, fov = from_eye(points, eye_b, 1.0)
        look_at(new_camera(scene, fov), Vector(eye_b), target)
        add_lights(LIGHTINGS["key"])
        scene.render.resolution_x = scene.render.resolution_y = args.size
        scene.render.filepath = str(args.out / f"{i}_{c['object']}.png")
        bpy.ops.render.render(write_still=True)
        print(f"NEGATIVE {i} {c['object']} -> {scene.render.filepath}", flush=True)


if __name__ == "__main__":
    main()
