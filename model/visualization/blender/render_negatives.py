"""
The negatives (Demo 3): a mug posture and an object it turned down at a distance, one
image per object, each seen through the participant's eyes (core/export_negatives.py,
its order: a shape with nothing of a mug's, a mug's handle turned away, a look-alike).
tools/compose_negatives.py lays them out with their marks.

Runs inside Blender:
  blender -b --factory-startup --python render_negatives.py -- --scenes <scenes_negatives>
          --out <dir> [--far 1.0] [--size 1400] [--samples 128]
writes <dir>/<index>_<object>.png, on render_hero's floor; <index>_<object>_content.png,
the hand and object alone, for the figure to fade the floor under; and boxes.json, for
each image where the object and everything in view fall in the frame.

Everything as render_hero draws the overview figure: the hand frozen in its posture
relative to the eye, the object brought straight towards the eye across the floor and
set down on it, the key light and occlusion. One floor under the lowest hand and one
camera at the eye, upright, framing every hand, object and shadow, so the floor runs on
from image to image and sizes compare. The object keeps its grey: the mark carries the
verdict.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bl_common import look_at, new_camera, script_args, world_verts  # noqa: E402
from bl_hand import skeleton_points  # noqa: E402
from render_hero import (FLOOR_FAR_M, GROUND, LIGHTINGS, add_ground, add_lights, build, cast_shadows, content_box,  # noqa: E402
                         fresh_scene, from_eye, points_box)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--far", type=float, default=FLOOR_FAR_M, help="metres across the floor the object is shown from the eye")
    p.add_argument("--size", type=int, default=1400)
    p.add_argument("--samples", type=int, default=128)
    args = script_args(p)
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    args.light = "key"
    spec = json.loads((args.scenes / "negatives.json").read_text(encoding="utf-8"))

    def rebuilt(c, samples):
        """A fresh scene with this clip's hand and object, relative to the eye."""
        eye = np.array(c["eye"])
        pose = dict(object=c["object"], obj_rot=c["obj"]["rot"], obj_trans=(np.array(c["obj"]["trans"]) - eye).tolist())
        scene = fresh_scene(samples)
        parts = build(args, spec, (np.array(c["hand"]) - eye).tolist(), pose)
        bpy.context.view_layer.update()
        return scene, parts

    # One floor, under the lowest hand, and one camera, framing every hand, object and shadow.
    args.floor_z = min(float(skeleton_points((np.array(c["hand"]) - np.array(c["eye"])).tolist(), spec["skeleton"])[:, 2].min())
                       for c in spec["clips"]) - spec["joint_radius"] - GROUND["drop"]
    views = {}
    for c in spec["clips"]:
        _, parts = rebuilt(c, 8)
        points = np.vstack([world_verts(o) for o in parts])
        views[c["object"]] = np.vstack([points, cast_shadows(points, args.floor_z, LIGHTINGS[args.light])])
    target, fov = from_eye(np.vstack(list(views.values())), np.zeros(3), 1.0)

    boxes = {}
    for i, c in enumerate(spec["clips"]):
        scene, parts = rebuilt(c, args.samples)
        cam = new_camera(scene, fov)
        look_at(cam, Vector((0.0, 0.0, 0.0)), target)
        ground = add_ground(args.floor_z)
        add_lights(LIGHTINGS[args.light])
        scene.render.resolution_x = scene.render.resolution_y = args.size
        bpy.context.view_layer.update()
        name = f"{i}_{c['object']}"
        boxes[name] = dict(view=points_box(scene, cam, views[c["object"]]), object=content_box(scene, cam, parts[-1:]))
        scene.render.filepath = str(args.out / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        ground.hide_render = True
        scene.render.filepath = str(args.out / f"{name}_content.png")
        bpy.ops.render.render(write_still=True)
        print(f"NEGATIVE {name}: fov {fov:.1f}, floor {-args.floor_z:.2f} m under the eye", flush=True)
    (args.out / "boxes.json").write_text(json.dumps(boxes, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
