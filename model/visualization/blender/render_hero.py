"""
The overview figure's renders (Demo 1): one transparent PNG per panel, from
core/export_hero.py's poses, for tools/compose_hero.py to lay out.

Runs inside Blender:
  blender -b --factory-startup --python render_hero.py -- --scenes <scenes_hero>
          --out <dir> [--panels row0 gesture1 ...] [--height 900] [--samples 128]
          [--heat warm|violet] [--far 1.0]
writes <dir>/<panel>.png, each ASPECT[kind] wide to 1 tall.

Every panel is seen through the participant's eyes: from where the headset was at that
frame, turned and zoomed so the hand and object fill about FILL of the frame, upright
(the head's roll left out). The poses are as recorded, no floor; an object out of reach
is brought along the line of sight to FAR_M from the eye, so it stays where it was seen
but is not lost in the distance.

  row<k>_oor       out of reach: the gesture, the object where it was presented
  row<k>_ir        in reach: the grasp
  row<k>_ir_heat   the same, the object's surface coloured by distance to the nearest
                   hand joint (CONTACT)
  gesture<g>       out of reach: the session's own object, the gesture made for it
  gesture<g>_no    out of reach: the posture frozen at a replacement object that did not
                   fit
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bl_common  # noqa: E402
from bl_common import (Y_UP_TO_Z_UP, add_lights, add_object, look_at, material, new_camera,  # noqa: E402
                       ramp_color, reset_scene, script_args, world_verts)
from bl_hand import add_skeleton  # noqa: E402
from org_style import BONE_HEX, JOINT_HEX, OBJECT_HEX  # noqa: E402

ASPECT = dict(row=1.0, gesture=1.0)  # width to height, per kind of panel
FILL = 0.90    # share of the frame's limiting dimension the hand and object span
FAR_M = 1.0    # an object out of reach (presented ~1.9 m off) is shown this far from the eye
BEHIND = 180.0  # the camera's azimuth, for the lights: the eye is behind the hand

# The contact colouring: each surface point by its distance to the nearest of the 21
# joints, full at near_cm and fading to the object's grey by far_cm. Joints sit inside
# the finger, so a finger resting on the surface leaves its joint ~1 cm off it.
CONTACT = dict(near_cm=1.0, far_cm=3.0)
HEAT_RAMPS = {
    "warm": ("#f0c75e", "#e0702e", "#b52a2a"),
    "violet": ("#d9b8e8", "#a65cc8", "#6a1f9a"),
}


# --------------------------------------------------------------------------- look

def add_hand(hand, spec):
    return add_skeleton(hand, spec["skeleton"], spec["joint_radius"], spec["bone_radius"],
                        material("Joint", JOINT_HEX, 0.3), material("Bone", BONE_HEX, 0.35))


def heat_material():
    """Base colour from each vertex's 'contact' colour, as paint_heat paints it."""
    mat = material("Contact", OBJECT_HEX, 0.55, 0.3)
    tree = mat.node_tree
    attr = tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "contact"
    tree.links.new(attr.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"])
    return mat


def paint_heat(obj, hand, ramp):
    """
    Each vertex coloured by its distance to the nearest joint (CONTACT): the object's grey
    at far_cm and beyond, running along `ramp` to its last stop at near_cm. A colour
    attribute, not a float one through a ramp node: Cycles read no float attribute off
    these meshes. Returns the distances, in cm.
    """
    verts = world_verts(obj)
    joints = np.array(hand) @ np.array(Y_UP_TO_Z_UP).T
    d = np.linalg.norm(verts[:, None] - joints[None], axis=-1).min(axis=1) * 100
    heat = np.clip((CONTACT["far_cm"] - d) / (CONTACT["far_cm"] - CONTACT["near_cm"]), 0.0, 1.0)
    lut = np.array([ramp_color((OBJECT_HEX, *ramp), x) for x in np.linspace(0.0, 1.0, 256)], np.float32)
    obj.data.color_attributes.new("contact", "FLOAT_COLOR", "POINT").data.foreach_set(
        "color", lut[np.round(heat * 255).astype(int)].ravel())
    return d


# --------------------------------------------------------------------------- panels

def to_blender(p):
    return np.array(Y_UP_TO_Z_UP) @ np.asarray(p)


def place(args, pose, mat):
    """The pose's object, an object out of reach brought to FAR_M along the line of sight."""
    eye, trans = np.array(pose["eye"]), np.array(pose["obj_trans"])
    off = trans - eye
    if np.linalg.norm(off) > args.far:
        trans = eye + off / np.linalg.norm(off) * args.far
    return add_object(args.scenes / f"{pose['object']}.npz", pose["obj_rot"], trans.tolist(), mat)


def grey():
    return material("Object", OBJECT_HEX, 0.55, 0.3)


def panels(spec):
    """{panel name: (kind, pose, builder)} for every panel the scene holds."""
    out = {}
    for k, row in enumerate(spec["rows"]):
        out[f"row{k}_oor"] = ("row", row["oor"], lambda a, p=row["oor"]: build(a, spec, p))
        out[f"row{k}_ir"] = ("row", row["ir"], lambda a, p=row["ir"]: build(a, spec, p))
        out[f"row{k}_ir_heat"] = ("row", row["ir"], lambda a, p=row["ir"]: build(a, spec, p, heat=True))
    for g, gesture in enumerate(spec["gestures"]):
        out[f"gesture{g}"] = ("gesture", gesture["target"], lambda a, p=gesture["target"]: build(a, spec, p))
        out[f"gesture{g}_no"] = ("gesture", gesture["no"], lambda a, p=gesture["no"]: build(a, spec, p))
    return out


def build(args, spec, pose, heat=False):
    if not heat:
        return add_hand(pose["hand"], spec) + [place(args, pose, grey())]
    obj = place(args, pose, heat_material())
    obj.data = obj.data.copy()  # the colours are this object's alone
    bpy.context.view_layer.update()
    d = paint_heat(obj, pose["hand"], HEAT_RAMPS[args.heat])
    print(f"  contact on the {pose['object']}: nearest joint {d.min():.2f} cm off the surface", flush=True)
    return add_hand(pose["hand"], spec) + [obj]


# --------------------------------------------------------------------------- render

def fresh_scene(samples):
    scene = reset_scene(samples)
    bl_common._MESHES.clear()  # the reset took the meshes with it
    return scene


def from_eye(points, eye, aspect):
    """
    (target, vertical field of view) for a camera at `eye`, upright, that centres the
    points and spans FILL of the frame with them.
    """
    q = points - eye
    d = (q / np.linalg.norm(q, axis=1, keepdims=True)).mean(axis=0)
    for _ in range(4):  # re-centre on the points' extent on screen, which the mean is not
        d /= np.linalg.norm(d)
        right = np.cross(d, (0.0, 0.0, 1.0))
        right /= np.linalg.norm(right)
        up = np.cross(right, d)
        depth = q @ d
        u, v = (q @ right) / depth, (q @ up) / depth
        d = d + right * (u.min() + u.max()) / 2 + up * (v.min() + v.max()) / 2
    half_u, half_v = (u.max() - u.min()) / 2, (v.max() - v.min()) / 2
    tan_half = max(half_v, half_u / aspect) / FILL
    print(f"    content {half_u / half_v:.2f} wide to 1 tall", flush=True)
    return Vector(eye + d / np.linalg.norm(d)), math.degrees(2 * math.atan(tan_half))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panels", nargs="+", help="every panel whose name starts with one of these")
    p.add_argument("--height", type=int, default=900)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--heat", choices=sorted(HEAT_RAMPS), default="warm")
    p.add_argument("--far", type=float, default=FAR_M, help="metres an object out of reach is shown from the eye")
    args = script_args(p)
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((args.scenes / "hero.json").read_text(encoding="utf-8"))
    every = panels(spec)
    for name, (kind, pose, builder) in every.items():
        if args.panels and not any(name.startswith(x) for x in args.panels):
            continue
        scene = fresh_scene(args.samples)
        parts = builder(args)
        bpy.context.view_layer.update()
        eye = to_blender(pose["eye"])
        print(f"PANEL {name}", flush=True)
        target, fov = from_eye(np.vstack([world_verts(o) for o in parts]), eye, ASPECT[kind])
        look_at(new_camera(scene, fov), Vector(eye), target)
        add_lights(BEHIND)
        scene.render.resolution_y = args.height
        scene.render.resolution_x = round(args.height * ASPECT[kind])
        scene.render.filepath = str(args.out / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        print(f"  fov {fov:.1f} -> {scene.render.filepath}", flush=True)


if __name__ == "__main__":
    main()
