"""
The overview figure's right half as it happens (Demo 1, to lay over the figure): its
frozen grasp meeting the figure's two replacement objects (core/export_hero.py), seen
through the participant's eyes as the figure's panels are.

Runs inside Blender:
  blender -b --factory-startup --python closeup_swap.py -- --scenes <scenes_hero>
          --out <file.mp4> [--turn 5] [--width 1920] [--samples 64] [--stills 2 5 9]

It starts with the mug in the hand. Then each replacement takes one turn of --turn
seconds, its beats as shares of the turn (TURN):

  in      the last object fades out; the replacement fades in as a ghost, standing where
          the mug stood, turned as it was presented out of reach
  far     the judgement made at a distance pops up in the corner, in ink
  reach   if it was brought within reach: it moves to where it was held and turns solid;
          if not, it stays as it is
  near    the judgement in reach replaces the first, in the outcome's colour (one turned
          down at a distance keeps its cross, now coloured)
  out     everything of this turn fades

and after the last, the mug comes back. The hand stays frozen throughout, the same in
every turn, as the figure draws it. The objects keep their grey: the marks carry the
verdict.

One camera at the eye, upright, still, framing the hand and every object at each of its
poses, and their shadows; the figure's key light and occlusion. No floor but a shadow catcher under the
lowest of them, so the frames come out on the page colour with only the shadows on it.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bl_common import (Y_UP_TO_Z_UP, add_floor, add_object, fade_by, hex_to_linear, look_at, material,  # noqa: E402
                       new_camera, object_attr, page_world, script_args, video_args, world_verts, write_output)
from bl_hand import skeleton_points  # noqa: E402
from org_style import CHECK, CROSS, INK, OBJECT_HEX, VERDICT_HEX  # noqa: E402
from render_hero import LIGHTINGS, add_hand, add_lights, cast_shadows, fresh_scene, from_eye, occluded  # noqa: E402

INTRO, OUTRO = 1.0, 1.0  # seconds of the mug in the hand, before and after
# A turn's beats, as shares of it: (start, end).
TURN = dict(fade_in=(0.0, 0.1), far=(0.1, 0.16), reach=(0.36, 0.6), near=(0.6, 0.66), fade_out=(0.9, 1.0))
ASPECT = 16 / 9
FILL = 0.92     # of the frame the hand, the objects and their shadows span
GHOST_ALPHA = 0.35  # a replacement not yet in reach: enough of it to tell what it is
DROP = 0.04     # m: the shadow catcher under the lowest hand or object
MARK = dict(depth=0.15, corner=0.80, height=0.16, pop=0.7)  # m before the eye; share of the half-frame; of the frame; scale it pops from


# --------------------------------------------------------------------------- look

def shown_material(name):
    """An object that fades: opacity = "shown" x (GHOST_ALPHA .. 1 as "solid" goes 0 .. 1)."""
    mat = occluded(material(name, OBJECT_HEX, 0.55, 0.3), LIGHTINGS["key"]["ao"])
    fade_by(mat, "solid", GHOST_ALPHA, 1.0)
    tree = mat.node_tree
    solid = next(n for n in tree.nodes if n.type == "MAP_RANGE")
    mix = solid.outputs["Result"].links[0].to_node
    opacity = tree.nodes.new("ShaderNodeMath")
    opacity.operation = "MULTIPLY"
    tree.links.new(solid.outputs["Result"], opacity.inputs[0])
    tree.links.new(object_attr(tree, "shown"), opacity.inputs[1])
    tree.links.new(opacity.outputs[0], mix.inputs[0])
    return mat


def mark_material(hex_color):
    """A flat glyph in exactly this colour (emission under the Standard view), fading by "shown"."""
    mat = bpy.data.materials.new("Mark")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.remove(tree.nodes["Principled BSDF"])
    glow = tree.nodes.new("ShaderNodeEmission")
    glow.inputs["Color"].default_value = hex_to_linear(hex_color)
    clear, mix = tree.nodes.new("ShaderNodeBsdfTransparent"), tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(object_attr(tree, "shown"), mix.inputs[0])
    tree.links.new(clear.outputs[0], mix.inputs[1])
    tree.links.new(glow.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
    return mat


# --------------------------------------------------------------------------- scene

def placed(npz, rot, trans, name):
    obj = add_object(npz, rot, trans, shown_material(name))
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = obj.matrix_world.to_quaternion()
    return obj


def add_mark(text, hex_color, font, at, camera, size):
    curve = bpy.data.curves.new("Mark", "FONT")
    curve.body, curve.font, curve.size = text, font, size
    curve.align_x, curve.align_y = "RIGHT", "TOP"
    curve.materials.append(mark_material(hex_color))
    mark = bpy.data.objects.new("Mark", curve)
    bpy.context.scene.collection.objects.link(mark)
    mark.location = at
    face = mark.constraints.new("TRACK_TO")
    face.target, face.track_axis, face.up_axis = camera, "TRACK_Z", "UP_Y"
    return mark


# --------------------------------------------------------------------------- keys

class Keys:
    def __init__(self, fps):
        self.fps = fps

    def frame(self, t):
        return round(t * self.fps) + 1

    def prop(self, obj, name, *times_values):
        for t, v in times_values:
            obj[name] = v
            obj.keyframe_insert(f'["{name}"]', frame=self.frame(t))

    def pose(self, obj, t, location, rotation):
        obj.location, obj.rotation_quaternion = location, rotation
        obj.keyframe_insert("location", frame=self.frame(t))
        obj.keyframe_insert("rotation_quaternion", frame=self.frame(t))

    def visible(self, obj, *spans):
        """
        Rendered only within these (start, end) spans. A faded-out object is still a
        transparent surface for every ray through it, and enough of them stacked up runs
        out Cycles' transparent bounces and paints black, so out of its spans it goes.
        """
        def key(t, hidden):
            obj.hide_render = hidden
            obj.keyframe_insert("hide_render", frame=self.frame(t))
        key(0.0, True)
        for start, end in spans:
            key(start, False)
            key(end + 1 / self.fps, True)

    def pop(self, mark, start, end):
        """In over 0.25 s from start, growing from MARK['pop'], out over 0.25 s to end."""
        self.visible(mark, (start, end))
        self.prop(mark, "shown", (0.0, 0.0), (start, 0.0), (start + 0.25, 1.0), (end - 0.25, 1.0), (end, 0.0))
        for t, s in ((start, MARK["pop"]), (start + 0.25, 1.0)):
            mark.scale = (s, s, s)
            mark.keyframe_insert("scale", frame=self.frame(t))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--turn", type=float, default=5.0, help="seconds per replacement object")
    p.add_argument("--samples", type=int, default=64)
    args = script_args(video_args(p, width=1920))
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    spec = json.loads((args.scenes / "hero.json").read_text(encoding="utf-8"))
    poses = spec["poses"]
    ir = poses["ir"]
    # (as presented, as held or None, judgement at a distance, outcome's colour)
    reps = [(poses["red"], None, CROSS, VERDICT_HEX[poses["red"]["verdict"]]),
            (poses["amber_far"], poses["amber_near"], CHECK, VERDICT_HEX[poses["amber_far"]["verdict"]])]

    scene = fresh_scene(args.samples)
    scene.cycles.transparent_max_bounces = 64  # ghosts seen through ghosts
    scene.cycles.denoising_input_passes = "RGB"  # a ghost's albedo is as grainy as its colour
    page_world(scene)
    own = placed(args.scenes / f"{ir['object']}.npz", ir["obj_rot"], ir["obj_trans"], "Own")
    hand = add_hand(ir["hand"], spec)
    bpy.context.view_layer.update()
    bottom = world_verts(own)[:, 2].min()

    # Each replacement: one object, keyed from its far pose to its held one (if any).
    objs, keyed_poses = [], []
    for i, (far_pose, near_pose, _, _) in enumerate(reps):
        obj = placed(args.scenes / f"{far_pose['object']}.npz", far_pose["obj_rot"], ir["obj_trans"], f"Rep{i}")
        bpy.context.view_layer.update()
        obj.location.z += bottom - world_verts(obj)[:, 2].min()  # standing where the mug stood
        far = (obj.location.copy(), obj.rotation_quaternion.copy())
        near = None
        if near_pose:
            m = Y_UP_TO_Z_UP.to_4x4() @ Matrix([[*r, t] for r, t in zip(near_pose["obj_rot"], near_pose["obj_trans"])]
                                               + [[0, 0, 0, 1]])
            loc, rot, _ = m.decompose()
            if rot.dot(far[1]) < 0:  # the short way round
                rot.negate()
            near = (loc, rot)
        objs.append(obj)
        keyed_poses.append((far, near))

    # Frame the hand, the mug, and every replacement at each of its poses.
    points = [world_verts(own), skeleton_points(ir["hand"], spec["skeleton"])]
    for obj, poses_of in zip(objs, keyed_poses):
        for pose in filter(None, poses_of):
            obj.location, obj.rotation_quaternion = pose
            bpy.context.view_layer.update()
            points.append(world_verts(obj))
    points = np.vstack(points)
    floor_z = float(points[:, 2].min()) - spec["joint_radius"] - DROP
    add_floor(floor_z, (0.0, 0.0))
    eye = Vector((0.0, 0.0, 0.0))
    target, fov = from_eye(np.vstack([points, cast_shadows(points, floor_z, LIGHTINGS["key"])]), np.zeros(3),
                           ASPECT, FILL)
    cam = new_camera(scene, fov)
    look_at(cam, eye, target)
    add_lights(LIGHTINGS["key"])

    keys = Keys(args.fps)
    T = args.turn
    turns = [INTRO + i * T for i in range(len(reps))]
    end = turns[-1] + T + OUTRO
    at = lambda i, beat, k=0: turns[i] + TURN[beat][k] * T  # noqa: E731
    keys.prop(own, "solid", (0.0, 1.0))
    keys.visible(own, (0.0, at(0, "fade_in", 1)), (at(len(reps) - 1, "fade_out"), end))
    keys.prop(own, "shown", (0.0, 1.0), (at(0, "fade_in"), 1.0), (at(0, "fade_in", 1), 0.0),
              (at(len(reps) - 1, "fade_out"), 0.0), (at(len(reps) - 1, "fade_out", 1), 1.0))

    # The marks, in the frame's top right corner, just before the eye so nothing hides them.
    bpy.context.view_layer.update()
    rot = cam.matrix_world.to_3x3()
    forward, right, up = rot @ Vector((0, 0, -1)), rot @ Vector((1, 0, 0)), rot @ Vector((0, 1, 0))
    tan_v = np.tan(cam.data.angle_y / 2)
    d = MARK["depth"]
    corner = eye + forward * d + right * (tan_v * ASPECT * MARK["corner"] * d) + up * (tan_v * MARK["corner"] * d)
    size = 2 * tan_v * d * MARK["height"]
    font = bpy.data.fonts.load(spec["mark_font"])

    for i, ((far_pose, near_pose, far_text, color), obj, (far, near)) in enumerate(zip(reps, objs, keyed_poses)):
        r0, r1 = at(i, "reach"), at(i, "reach", 1)
        keys.visible(obj, (at(i, "fade_in"), at(i, "fade_out", 1)))
        keys.prop(obj, "shown", (0.0, 0.0), (at(i, "fade_in"), 0.0), (at(i, "fade_in", 1), 1.0),
                  (at(i, "fade_out"), 1.0), (at(i, "fade_out", 1), 0.0))
        keys.prop(obj, "solid", (0.0, 0.0), (r0, 0.0), (r1, 1.0 if near else 0.0))
        keys.pose(obj, 0.0, *far)
        keys.pose(obj, r0, *far)
        if near:
            keys.pose(obj, r1, *near)
        keys.pop(add_mark(far_text, INK, font, corner, cam, size), at(i, "far"), at(i, "near"))
        keys.pop(add_mark(CROSS, color, font, corner, cam, size), at(i, "near"), at(i, "fade_out", 1))
        print(f"TURN {i}: {far_pose['object']:<15} {far_pose['verdict']:<18} {turns[i]:.1f}-{turns[i] + T:.1f}s",
              flush=True)

    scene.render.resolution_x, scene.render.resolution_y = args.width, round(args.width / ASPECT)
    scene.frame_start, scene.frame_end = 1, keys.frame(end)
    print(f"SWAP {ir['object']}: {len(reps)} turns of {T:g}s, {end:.1f}s in all; fov {fov:.1f}", flush=True)
    write_output(scene, args.out, args.fps, args.stills)


if __name__ == "__main__":
    main()
