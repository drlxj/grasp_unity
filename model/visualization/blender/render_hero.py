"""
The overview figure's renders (Demo 1): one transparent PNG per panel, from
core/export_hero.py's poses, for tools/compose_hero.py to lay out.

Runs inside Blender:
  blender -b --factory-startup --python render_hero.py -- --scenes <scenes_hero>
          --out <dir> [--panels ir red ...] [--height 1400] [--samples 128]
          [--heat warm|violet] [--light key|flat] [--far 0.7]
writes <dir>/<panel>.png, each ASPECT[panel] wide to 1 tall (1 if not listed).

Every panel is seen through the participant's eyes, from one camera: the poses are each
relative to the headset at their own frame, so the camera stands at the origin, upright,
turned and zoomed once to hold every panel's hand and object within FILL of the frame.
No floor; an object out of reach is brought along the line of sight to FAR_M from the
eye, so it stays where it was seen but is not lost in the distance.

  oor          out of reach: the gesture, the mug where it was presented
  ir           in reach: the grasp (also the compatibility half's base: the grasp frozen)
  ir_heat      the same, the mug's surface coloured by distance to the nearest joint
               (CONTACT)
  red          the frozen grasp and a replacement turned down at a distance, out of reach
  amber_far    the frozen grasp and a replacement accepted at a distance, out of reach ...
  amber_near   ... and brought within reach, where it failed

The frozen grasp is ir's hand in every compatibility panel, the same posture in the
same place before the same camera. The figure crops each panel to what it shows, so
they render at a height to spare.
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
from bl_common import (LIGHTS, Y_UP_TO_Z_UP, add_object, direction, look_at, material, new_camera,  # noqa: E402
                       ramp_color, reset_scene, script_args, world_verts)
from bl_hand import add_skeleton  # noqa: E402
from org_style import BONE_HEX, CONTACT_CM, CONTACT_RAMP, JOINT_HEX, OBJECT_HEX  # noqa: E402

ASPECT = {}  # width to height, per panel (1 if not listed): the same vertical view
FILL = 0.90    # share of the frame's limiting dimension the hand and object span
FAR_M = 0.7    # an object out of reach (presented ~1.9 m off) is shown this far from the eye
BEHIND = 180.0  # the camera's azimuth, for the lights: the eye is behind the hand

# The light, by --light. `flat` is bl_common's, the stage's; `key` gives the faces of an
# object apart: one strong sun from the side and above, little fill or world light, and
# ambient occlusion darkening the object's creases and inner faces. Azimuths are from
# the camera's, as bl_common.LIGHTS gives them.
LIGHTINGS = {
    "flat": dict(suns=LIGHTS, world=0.18, ao=0.0),
    "key": dict(suns={
        "key": dict(azimuth=-95.0, elevation=35.0, strength=3.6, angle=4.0, shadow=True),
        "fill": dict(azimuth=70.0, elevation=15.0, strength=0.2, angle=30.0, shadow=False),
        "rim": dict(azimuth=160.0, elevation=40.0, strength=0.9, angle=15.0, shadow=False),
    }, world=0.05, ao=0.85),
}
AO_DISTANCE = 0.04  # m: the reach of the occlusion, about a finger's width

# The contact colouring: each surface point by its distance to the nearest of the 21
# joints, full at near_cm and fading to the object's grey by far_cm. Joints sit inside
# the finger, so a finger resting on the surface leaves its joint ~1 cm off it.
CONTACT = dict(near_cm=CONTACT_CM[0], far_cm=CONTACT_CM[1])
HEAT_RAMPS = {
    "warm": CONTACT_RAMP,
    "violet": ("#d9b8e8", "#a65cc8", "#6a1f9a"),
}


# --------------------------------------------------------------------------- look

def add_hand(hand, spec):
    return add_skeleton(hand, spec["skeleton"], spec["joint_radius"], spec["bone_radius"],
                        material("Joint", JOINT_HEX, 0.3), material("Bone", BONE_HEX, 0.35))


def add_lights(lighting):
    for name, spec in lighting["suns"].items():
        light = bpy.data.lights.new(name, "SUN")
        light.energy = spec["strength"]
        light.angle = math.radians(spec["angle"])
        light.use_shadow = spec["shadow"]
        obj = bpy.data.objects.new(name, light)
        bpy.context.scene.collection.objects.link(obj)
        look_at(obj, direction(BEHIND + spec["azimuth"], spec["elevation"]))
    bpy.context.scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = lighting["world"]


def occluded(mat, amount):
    """The material's base colour darkened by ambient occlusion, by `amount` (0 to 1)."""
    if amount <= 0:
        return mat
    tree = mat.node_tree
    base = tree.nodes["Principled BSDF"].inputs["Base Color"]
    ao = tree.nodes.new("ShaderNodeAmbientOcclusion")
    ao.inputs["Distance"].default_value = AO_DISTANCE
    ao.samples = 16
    mix = tree.nodes.new("ShaderNodeMix")
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    mix.inputs["Factor"].default_value = amount
    if base.is_linked:
        tree.links.new(base.links[0].from_socket, mix.inputs["A"])
    else:
        mix.inputs["A"].default_value = base.default_value
    tree.links.new(ao.outputs["AO"], mix.inputs["B"])
    tree.links.new(mix.outputs["Result"], base)
    return mat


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

def place(args, pose, mat):
    """The pose's object, an object out of reach brought to FAR_M along the line of sight."""
    trans = np.array(pose["obj_trans"])
    if np.linalg.norm(trans) > args.far:
        trans = trans / np.linalg.norm(trans) * args.far
    return add_object(args.scenes / f"{pose['object']}.npz", pose["obj_rot"], trans.tolist(), mat)


def grey(args):
    return occluded(material("Object", OBJECT_HEX, 0.55, 0.3), LIGHTINGS[args.light]["ao"])


def panels(spec):
    """{panel name: (hand, object pose, heat)}."""
    p = spec["poses"]
    held = p["ir"]["hand"]
    return dict(oor=(p["oor"]["hand"], p["oor"], False), ir=(held, p["ir"], False), ir_heat=(held, p["ir"], True),
                red=(held, p["red"], False),
                amber_far=(held, p["amber_far"], False), amber_near=(held, p["amber_near"], False))


def build(args, spec, hand, pose, heat=False):
    if not heat:
        return add_hand(hand, spec) + [place(args, pose, grey(args))]
    obj = place(args, pose, occluded(heat_material(), LIGHTINGS[args.light]["ao"]))
    obj.data = obj.data.copy()  # the colours are this object's alone
    bpy.context.view_layer.update()
    d = paint_heat(obj, hand, HEAT_RAMPS[args.heat])
    print(f"  contact on the {pose['object']}: nearest joint {d.min():.2f} cm off the surface", flush=True)
    return add_hand(hand, spec) + [obj]


# --------------------------------------------------------------------------- render

def fresh_scene(samples):
    scene = reset_scene(samples)
    bl_common._MESHES.clear()  # the reset took the meshes with it
    return scene


def from_eye(points, eye, aspect, fill=FILL):
    """
    (target, vertical field of view) for a camera at `eye`, upright, that centres the
    points and spans `fill` of the frame with them.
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
    tan_half = max(half_v, half_u / aspect) / fill
    print(f"    content {half_u / half_v:.2f} wide to 1 tall", flush=True)
    return Vector(eye + d / np.linalg.norm(d)), math.degrees(2 * math.atan(tan_half))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panels", nargs="+", help="every panel whose name starts with one of these")
    p.add_argument("--height", type=int, default=1400)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--heat", choices=sorted(HEAT_RAMPS), default="warm")
    p.add_argument("--light", choices=sorted(LIGHTINGS), default="key")
    p.add_argument("--far", type=float, default=FAR_M, help="metres an object out of reach is shown from the eye")
    args = script_args(p)
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((args.scenes / "hero.json").read_text(encoding="utf-8"))
    every = panels(spec)

    # One camera for all: fit to every panel's hand and object at once.
    points = []
    for hand, pose, _ in every.values():
        fresh_scene(8)
        parts = build(args, spec, hand, pose)
        bpy.context.view_layer.update()
        points.append(np.vstack([world_verts(o) for o in parts]))
    eye = np.zeros(3)
    target, fov = from_eye(np.vstack(points), eye, 1.0)
    print(f"CAMERA fov {fov:.1f}", flush=True)

    for name, (hand, pose, heat) in every.items():
        if args.panels and not any(name.startswith(x) for x in args.panels):
            continue
        scene = fresh_scene(args.samples)
        build(args, spec, hand, pose, heat)
        look_at(new_camera(scene, fov), Vector(eye), target)
        add_lights(LIGHTINGS[args.light])
        aspect = ASPECT.get(name, 1.0)
        scene.render.resolution_y = args.height
        scene.render.resolution_x = round(args.height * aspect)
        scene.render.filepath = str(args.out / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        print(f"PANEL {name} -> {scene.render.filepath}", flush=True)


if __name__ == "__main__":
    main()
