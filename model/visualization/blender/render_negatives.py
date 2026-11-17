"""
The negatives (Demo 3): a mug posture and an object it turned down at a distance, one
image per object, each seen through the participant's eyes (core/export_negatives.py,
its order: a shape with nothing of a mug's, a mug's handle turned away, a look-alike).
tools/compose_negatives.py lays them out with their marks.

Runs inside Blender:
  blender -b --factory-startup --python render_negatives.py -- --scenes <scenes_negatives>
          --out <dir> [--far 1.0] [--size 1400] [--samples 128] [--hand skeleton|fingers|fingers_grey|mano]
writes <dir>/<index>_<object>.png, on render_hero's floor; <index>_<object>_content.png,
the hand and object alone, for the figure to fade the floor under; and boxes.json, for
each image where everything in view falls in the frame.

Lit and floored as render_hero draws the overview figure, but laid out so the images
line up: each hand keeps its posture and turn, moved so the middle of its extent falls
where the three hands' middles average, then all lowered by LOWER_M; each object keeps
its turn, set down on the floor at --far from the eye, straight ahead beyond that point,
with clear floor between it and the hand in view: it is out of reach. One floor under the
lowest hand and one camera at the eye, upright, framing every hand, object and shadow,
so the floor runs on from image to image and sizes compare. The object keeps its grey:
the mark carries the verdict. --hand fingers draws each finger's joints in its own hue
(org_style.FINGER_HEX), --hand fingers_grey in a white-to-grey step per finger
(FINGER_GREY_HEX), and --hand mano draws the hand as core/fit_mano.py's MANO mesh,
moved as its skeleton is: trial looks; the figure is otherwise the same.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bl_common import (Y_UP_TO_Z_UP, hex_to_linear, link_mesh, look_at, material, new_camera, script_args,  # noqa: E402
                       world_verts)
from bl_hand import add_skeleton, skeleton_points, tint_material  # noqa: E402
from org_style import BONE_HEX, FINGER_GREY_HEX, FINGER_HEX, JOINT_HEX  # noqa: E402
from render_hero import (FLOOR_FAR_M, GROUND, LIGHTINGS, add_ground, add_hand, add_lights, cast_shadows,  # noqa: E402
                         fresh_scene, from_eye, grey, occluded, place, points_box)

LOWER_M = 0.12  # the hands and floor under the eye: seen from higher up, the hand clears the object beyond it


def finger_hand(hand, spec, hexes=FINGER_HEX):
    """The skeleton hand, each joint in its finger's colour of `hexes` (joints 1-4 thumb ... 17-20 little)."""
    colors = [hex_to_linear(JOINT_HEX if j == 0 else hexes[(j - 1) // 4]) for j in range(len(hand))]
    return add_skeleton(hand, spec["skeleton"], spec["joint_radius"], spec["bone_radius"],
                        tint_material(), material("Bone", BONE_HEX, 0.35), joint_colors=colors)


def mano_hand(verts, spec):
    """The MANO mesh (verts in the world's axes, spec["faces"]), smooth, in the joints' grey."""
    mesh = bpy.data.meshes.new("Hand")
    mesh.from_pydata((np.asarray(verts) @ np.array(Y_UP_TO_Z_UP).T).tolist(), [], spec["faces"])
    return [link_mesh("Hand", mesh, occluded(material("Hand", JOINT_HEX, 0.5), LIGHTINGS["key"]["ao"]))]


HANDS = dict(skeleton=add_hand, fingers=finger_hand, mano=mano_hand,
             fingers_grey=lambda hand, spec: finger_hand(hand, spec, FINGER_GREY_HEX))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--far", type=float, default=FLOOR_FAR_M, help="metres across the floor the object is shown from the eye")
    p.add_argument("--size", type=int, default=1400)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--hand", choices=sorted(HANDS), default="skeleton")
    args = script_args(p)
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    args.light = "key"
    spec = json.loads((args.scenes / "negatives.json").read_text(encoding="utf-8"))

    # Every hand's middle moved to the same point, in the world's axes, relative to the eye.
    raw = {c["object"]: np.array(c["hand"]) - np.array(c["eye"]) for c in spec["clips"]}
    middles = {name: (h.min(axis=0) + h.max(axis=0)) / 2 for name, h in raw.items()}
    anchor = np.mean(list(middles.values()), axis=0) - [0.0, LOWER_M, 0.0]
    hands = {name: (h - middles[name] + anchor).tolist() for name, h in raw.items()}
    # One floor, under the lowest hand, and one spot on it, straight ahead beyond that point.
    args.floor_z = min(float(skeleton_points(h, spec["skeleton"])[:, 2].min())
                       for h in hands.values()) - spec["joint_radius"] - GROUND["drop"]
    if args.hand == "mano":  # the meshes, moved as their skeletons; the floor under them
        mano = np.load(args.scenes / "mano.npz")
        spec["faces"] = mano["faces"].tolist()
        eyes = {c["object"]: np.array(c["eye"]) for c in spec["clips"]}
        hands = {name: mano[f"verts_{name}"] - eyes[name] - middles[name] + anchor for name in raw}
        args.floor_z = min(float((h @ np.array(Y_UP_TO_Z_UP).T)[:, 2].min()) for h in hands.values()) - GROUND["drop"]
    ahead = (np.array(Y_UP_TO_Z_UP) @ anchor)[:2]
    spot = ahead / np.linalg.norm(ahead) * args.far

    def rebuilt(c, samples):
        """A fresh scene with this clip's hand and object, laid out as above."""
        pose = dict(object=c["object"], obj_rot=c["obj"]["rot"], obj_trans=c["obj"]["trans"])
        scene = fresh_scene(samples)
        parts = HANDS[args.hand](hands[c["object"]], spec) + [place(args, pose, grey(args))]
        bpy.context.view_layer.update()
        obj, verts = parts[-1], world_verts(parts[-1])
        obj.location.x += spot[0] - (verts[:, 0].min() + verts[:, 0].max()) / 2
        obj.location.y += spot[1] - (verts[:, 1].min() + verts[:, 1].max()) / 2
        obj.location.z += args.floor_z - verts[:, 2].min()
        bpy.context.view_layer.update()
        return scene, parts

    # One camera, framing every hand, object and shadow.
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
        boxes[name] = dict(view=points_box(scene, cam, views[c["object"]]))
        scene.render.filepath = str(args.out / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        ground.hide_render = True
        scene.render.filepath = str(args.out / f"{name}_content.png")
        bpy.ops.render.render(write_still=True)
        print(f"NEGATIVE {name}: fov {fov:.1f}, floor {-args.floor_z:.2f} m under the eye", flush=True)
    (args.out / "boxes.json").write_text(json.dumps(boxes, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
