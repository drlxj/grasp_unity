"""
The negatives close-ups (Demo 3): a mug posture meeting an object it turned down at a
distance, one short clip per object, each seen through the participant's eyes and all of
the same length, so they can be laid side by side (core/export_negatives.py, its order:
a shape with nothing of a mug's, a mug's handle turned away, a look-alike).

Runs inside Blender, one clip per run:
  blender -b --factory-startup --python negative_clips.py -- --scenes <scenes_negatives>
          --clip 0 --out <dir/negatives.mp4> [--aspect 1] [--width 720] [--samples 32]
          [--stills 1 3 5]
writes <dir>/negatives_<clip>_<object>.mp4 (or .png stills).

A clip, in seconds (BEATS), the hand frozen in its posture throughout: the session's own
mug fades in, brought along the line of sight to render_hero.FAR_M from the eye, and a
blue check pops up in the corner -- the positive the posture was formed for; then the
check goes, the mug fades out and the replacement fades in where it stood, and a red
cross pops up: turned down at a distance. Then it holds to the end. Nothing moves
nearer: the clip shows what a negative is, not how it was collected. The objects keep
their grey: the marks carry the verdict.

The camera stays where the headset was at the out-of-reach frame, upright, framing the
hand and both objects.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bl_common import (Y_UP_TO_Z_UP, look_at, material, new_camera, object_attr, page_world,  # noqa: E402
                       reset_scene, script_args, video_args, world_verts, write_output)
from bl_hand import keyed_skeleton  # noqa: E402
from closeup_swap import Keys, add_mark  # noqa: E402
from org_style import BONE_HEX, CHECK, CROSS, JOINT_HEX, OBJECT_HEX, VERDICT_HEX  # noqa: E402
from render_hero import FAR_M, LIGHTINGS, add_lights, from_eye, occluded  # noqa: E402

# Seconds: (start, end) of each beat.
BEATS = dict(mug_in=(0.3, 0.8), check=(1.1, 2.7), mug_out=(2.7, 3.1), obj_in=(3.1, 3.6), cross=3.9)
END = 5.5
FILL = 0.80     # of the frame the hand and object span, leaving the corner to the mark
MARK = dict(depth=0.15, corner=0.80, height=0.20)  # m before the eye; share of the half-frame; of the frame


def fading_grey(name):
    """The figure's grey, occluded as there, its opacity the object's "shown" property."""
    mat = occluded(material(name, OBJECT_HEX, 0.55, 0.3), LIGHTINGS["key"]["ao"])
    tree = mat.node_tree
    out = tree.nodes["Material Output"]
    clear, mix = tree.nodes.new("ShaderNodeBsdfTransparent"), tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(object_attr(tree, "shown"), mix.inputs[0])
    tree.links.new(clear.outputs[0], mix.inputs[1])
    tree.links.new(tree.nodes["Principled BSDF"].outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def pose(obj_pose, eye):
    """(location, rotation) in Blender's world, brought to FAR_M from the eye."""
    off = np.array(obj_pose["trans"]) - eye
    trans = eye + off / np.linalg.norm(off) * FAR_M
    m = Y_UP_TO_Z_UP.to_4x4() @ Matrix([[*r, t] for r, t in zip(obj_pose["rot"], trans)] + [[0, 0, 0, 1]])
    loc, rot, _ = m.decompose()
    return loc, rot


def add_object(scenes, name, mat, obj_pose, eye):
    data = np.load(scenes / f"{name}.npz")
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(data["verts"].tolist(), [], data["faces"].tolist())
    mesh.validate()
    mesh.shade_smooth()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.rotation_mode = "QUATERNION"
    obj.location, obj.rotation_quaternion = pose(obj_pose, eye)
    return obj


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--clip", type=int, required=True, help="which of the negatives")
    p.add_argument("--aspect", type=float, default=1.0, help="frame width over height")
    p.add_argument("--samples", type=int, default=32)
    args = script_args(video_args(p, width=720))
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    spec = json.loads((args.scenes / "negatives.json").read_text(encoding="utf-8"))
    if not 0 <= args.clip < len(spec["clips"]):
        sys.exit(f"--clip must be 0-{len(spec['clips']) - 1}: {', '.join(c['object'] for c in spec['clips'])}")
    c = spec["clips"][args.clip]
    eye = np.array(c["eye"])

    scene = reset_scene(args.samples)
    scene.cycles.transparent_max_bounces = 32
    page_world(scene)
    keys = Keys(args.fps)

    joint, bone = material("Joint", JOINT_HEX, 0.3), material("Bone", BONE_HEX, 0.35)
    hand = keyed_skeleton(c["hand"], {}, spec, joint, bone, basis="OOR")
    mat = fading_grey("Object")  # one material: "shown" is read per object
    mug = add_object(args.scenes, c["mug"]["object"], mat, c["mug"], eye)
    obj = add_object(args.scenes, c["object"], mat, c["obj"], eye)

    # Framing: the hand and both objects.
    bpy.context.view_layer.update()
    points = np.vstack([world_verts(o) for o in (*hand, mug, obj)])
    eye_b = np.array(Y_UP_TO_Z_UP) @ eye
    target, fov = from_eye(points, eye_b, args.aspect, FILL)
    cam = new_camera(scene, fov)
    look_at(cam, Vector(eye_b), target)
    add_lights(LIGHTINGS["key"])

    # The beats: the mug in and out, the replacement in where it stood.
    (a, b), (c0, c1), (d0, d1) = BEATS["mug_in"], BEATS["mug_out"], BEATS["obj_in"]
    keys.prop(mug, "shown", (0.0, 0.0), (a, 0.0), (b, 1.0), (c0, 1.0), (c1, 0.0))
    keys.visible(mug, (a, c1))
    keys.prop(obj, "shown", (0.0, 0.0), (d0, 0.0), (d1, 1.0))
    keys.visible(obj, (d0, END + 1.0))

    # The marks, in the frame's top right corner, just before the eye so nothing hides them.
    bpy.context.view_layer.update()
    rot = cam.matrix_world.to_3x3()
    forward, right, up = rot @ Vector((0, 0, -1)), rot @ Vector((1, 0, 0)), rot @ Vector((0, 1, 0))
    tan_v = np.tan(cam.data.angle_y / 2)
    d = MARK["depth"]
    corner = Vector(eye_b) + forward * d + right * (tan_v * args.aspect * MARK["corner"] * d) \
        + up * (tan_v * MARK["corner"] * d)
    font = bpy.data.fonts.load(spec["mark_font"])
    for (text, color), (start, end) in (((CHECK, VERDICT_HEX["compatible"]), BEATS["check"]),
                                        ((CROSS, VERDICT_HEX[c["verdict"]]), (BEATS["cross"], END + 1.0))):
        mark = add_mark(text, color, font, corner, cam)
        mark.data.size = 2 * tan_v * d * MARK["height"]
        mark.data.align_x, mark.data.align_y = "RIGHT", "TOP"
        keys.pop(mark, start, end)  # an end past the last frame: it never fades

    n = keys.frame(END)
    scene.render.resolution_x, scene.render.resolution_y = args.width, round(args.width / args.aspect)
    scene.frame_start, scene.frame_end = 1, n
    print(f"CLIP {args.clip}: {c['mug']['object']} -> {c['object']} ({c['verdict']}), {END:.1f}s; fov {fov:.1f}",
          flush=True)
    write_output(scene, args.out.with_name(f"{args.out.stem}_{args.clip}_{c['object']}{args.out.suffix}"),
                 args.fps, args.stills)


if __name__ == "__main__":
    main()
