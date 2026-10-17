"""
The negatives close-ups (Demo 3): one session's frozen posture meeting the objects it was
shown, one short clip per object, each seen through the participant's eyes and all of
the same length, so they can be laid side by side. Clip 0 is the posture's own object,
the one it was formed for, as the reference; then one turned down at a distance and one
accepted at a distance and failed in reach (core/export_negatives.py, its order).

Runs inside Blender, one clip per run:
  blender -b --factory-startup --python negative_clips.py -- --scenes <scenes_negatives>
          --clip 0 --out <dir/negatives.mp4> [--aspect 1] [--width 720] [--samples 32]
          [--stills 1 3 5]
writes <dir>/negatives_<clip>_<object>.mp4 (or .png stills).

A clip, in seconds (BEATS): the hand alone, in the gesture; the object fades in where it
was presented, brought along the line of sight to render_hero.FAR_M from the eye as the
overview figure shows it; the judgement made at a distance pops up in the corner, a
cross in red (turned down: that is the verdict) or a check in ink; if the object was
brought within reach it moves to where it was held, the hand settling into its grasp,
and the judgement in reach replaces the first in the outcome's colour: a blue check, or
the amber check-to-cross of an object accepted at a distance and failed in reach. Then
it holds to the end. The objects keep their grey: the marks carry the verdict.

The camera stays where the headset was at the out-of-reach frame, upright, framing the
hand and the object at both its poses: the head turned a little as the participant
looked, which the clip leaves out.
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
from org_style import BONE_HEX, CHECK, CROSS, INK, JOINT_HEX, OBJECT_HEX, VERDICT_HEX  # noqa: E402
from render_hero import FAR_M, LIGHTINGS, add_lights, from_eye, occluded  # noqa: E402

# Seconds: (start, end) of each beat.
BEATS = dict(fade_in=(0.5, 1.0), far=(1.4, 1.6), reach=(2.4, 3.6), near=(3.9, 4.1))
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


def pose(obj_pose, eye=None):
    """(location, rotation) in Blender's world; with `eye`, brought to FAR_M from it."""
    trans = np.array(obj_pose["trans"])
    if eye is not None:
        off = trans - eye
        trans = eye + off / np.linalg.norm(off) * FAR_M
    m = Y_UP_TO_Z_UP.to_4x4() @ Matrix([[*r, t] for r, t in zip(obj_pose["rot"], trans)] + [[0, 0, 0, 1]])
    loc, rot, _ = m.decompose()
    return loc, rot


def marks(c):
    """(text, colour) at a distance and within reach (None if never brought there)."""
    if c["oor_label"] != 1:
        return (CROSS, VERDICT_HEX[c["verdict"]]), None
    near = CHECK if c["ir_label"] == 1 else f"{CHECK}→{CROSS}"
    return (CHECK, INK), (near, VERDICT_HEX[c["verdict"]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--clip", type=int, required=True, help="0 for the session's own object, then the negatives")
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
    reached = c["obj_ir"] is not None

    joint, bone = material("Joint", JOINT_HEX, 0.3), material("Bone", BONE_HEX, 0.35)
    hand = keyed_skeleton(c["hand_oor"], {"ir": c["hand_ir"]} if reached else {}, spec, joint, bone, basis="OOR")
    mat = fading_grey("Object")
    data = np.load(args.scenes / f"{c['object']}.npz")
    mesh = bpy.data.meshes.new(c["object"])
    mesh.from_pydata(data["verts"].tolist(), [], data["faces"].tolist())
    mesh.validate()
    mesh.shade_smooth()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(c["object"], mesh)
    scene.collection.objects.link(obj)
    obj.rotation_mode = "QUATERNION"

    far = pose(c["obj_oor"], eye)
    near = pose(c["obj_ir"]) if reached else None
    if near and near[1].dot(far[1]) < 0:  # the short way round
        near[1].negate()

    # Framing: the hand in both postures, the object at both poses.
    bpy.context.view_layer.update()
    points = [world_verts(o) for o in hand]
    for loc, rot in filter(None, (far, near)):
        obj.location, obj.rotation_quaternion = loc, rot
        bpy.context.view_layer.update()
        points.append(world_verts(obj))
    if reached:
        for o in hand:
            o.data.shape_keys.key_blocks["ir"].value = 1.0
        bpy.context.view_layer.update()
        points += [world_verts(o) for o in hand]
        for o in hand:
            o.data.shape_keys.key_blocks["ir"].value = 0.0
    eye_b = np.array(Y_UP_TO_Z_UP) @ eye
    target, fov = from_eye(np.vstack(points), eye_b, args.aspect, FILL)
    cam = new_camera(scene, fov)
    look_at(cam, Vector(eye_b), target)
    add_lights(LIGHTINGS["key"])

    # The beats.
    keys.prop(obj, "shown", (0.0, 0.0), (BEATS["fade_in"][0], 0.0), (BEATS["fade_in"][1], 1.0))
    keys.pose(obj, 0.0, *far)
    if reached:
        r0, r1 = BEATS["reach"]
        keys.pose(obj, r0, *far)
        keys.pose(obj, r1, *near)
        keys.shape(hand, "ir", (0.0, 0.0), (r0, 0.0), (r1, 1.0))

    # The marks, in the frame's top right corner, just before the eye so nothing hides them.
    bpy.context.view_layer.update()
    rot = cam.matrix_world.to_3x3()
    forward, right, up = rot @ Vector((0, 0, -1)), rot @ Vector((1, 0, 0)), rot @ Vector((0, 1, 0))
    tan_v = np.tan(cam.data.angle_y / 2)
    d = MARK["depth"]
    corner = Vector(eye_b) + forward * d + right * (tan_v * args.aspect * MARK["corner"] * d) \
        + up * (tan_v * MARK["corner"] * d)
    font = bpy.data.fonts.load(spec["mark_font"])
    far_mark, near_mark = marks(c)
    for (text, color), (start, end) in zip(filter(None, (far_mark, near_mark)),
                                           ((BEATS["far"][0], BEATS["near"][0] if near_mark else END + 1.0),
                                            (BEATS["near"][0], END + 1.0))):
        mark = add_mark(text, color, font, corner, cam)
        mark.data.size = 2 * tan_v * d * MARK["height"]
        mark.data.align_x, mark.data.align_y = "RIGHT", "TOP"
        keys.pop(mark, start, end)  # an end past the last frame: it never fades

    n = keys.frame(END)
    scene.render.resolution_x, scene.render.resolution_y = args.width, round(args.width / args.aspect)
    scene.frame_start, scene.frame_end = 1, n
    print(f"CLIP {args.clip}: {c['object']} ({c['verdict']}), {END:.1f}s; fov {fov:.1f}", flush=True)
    write_output(scene, args.out.with_name(f"{args.out.stem}_{args.clip}_{c['object']}{args.out.suffix}"),
                 args.fps, args.stills)


if __name__ == "__main__":
    main()
