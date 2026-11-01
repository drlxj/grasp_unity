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
Under everything, a floor (add_ground) just below the lowest hand or object within
reach, faintly tiled, fading out with distance and catching the shadows, so that near
and far read as near and far, not as small and large. An object out of reach is set
down on it, FLOOR_FAR_M across the floor from the eye in the direction it was
presented, so it is not lost in the distance.

The floor fills every frame, so each panel is also rendered without it, as
<dir>/<panel>_content.png, for the figure to fade the floor out at a cell's edges and
lay the hand and object back over it; and its content is written as a box in pixels to
<dir>/boxes.json, for the figure to crop by.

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
from bl_common import (LIGHTS, Y_UP_TO_Z_UP, add_object, direction, hex_to_linear, look_at, material,  # noqa: E402
                       new_camera, ramp_color, reset_scene, script_args, world_verts)
from bl_hand import add_skeleton, skeleton_points  # noqa: E402
from org_style import BONE_HEX, CONTACT_CM, CONTACT_RAMP, JOINT_HEX, OBJECT_HEX  # noqa: E402

ASPECT = dict(red=2.4)  # width to height, per panel (1 if not listed): the same vertical view, wider
FILL = 0.90    # share of the frame's limiting dimension the hand and object span
FLOOR_FAR_M = 1.0  # here: an object out of reach brought this far across the floor
OUT_OF_REACH_M = 1.0  # an object further from the eye than this was out of reach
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

# The floor: DROP under the lowest hand or object within reach, tiles TILE square in two
# greys a shade off the page, fading out between FADE metres from the eye.
GROUND = dict(drop=0.01, tile=0.05, fade=(0.9, 2.2), hexes=("#efeeea", "#e6e4df"))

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


def cast_shadows(points, z, lighting):
    """Where the points' shadows fall, from the lighting's key sun, on a floor at height z."""
    key = lighting["suns"]["key"]
    sun = np.array(direction(BEHIND + key["azimuth"], key["elevation"]))
    return points - sun[None] * ((points[:, 2] - z) / sun[2])[:, None]


def add_ground(z):
    """The floor at height z (Blender's), ahead of the eye at the origin."""
    bpy.ops.mesh.primitive_plane_add(size=8.0, location=(0.0, -3.5, z))
    ground = bpy.context.active_object
    mat = bpy.data.materials.new("Ground")
    mat.use_nodes = True
    tree = mat.node_tree
    bsdf, out = tree.nodes["Principled BSDF"], tree.nodes["Material Output"]
    bsdf.inputs["Roughness"].default_value = 0.9
    geo = tree.nodes.new("ShaderNodeNewGeometry")
    tiles = tree.nodes.new("ShaderNodeTexChecker")
    tiles.inputs["Scale"].default_value = 1.0 / GROUND["tile"]
    tiles.inputs["Color1"].default_value, tiles.inputs["Color2"].default_value = map(hex_to_linear, GROUND["hexes"])
    tree.links.new(geo.outputs["Position"], tiles.inputs["Vector"])
    tree.links.new(tiles.outputs["Color"], bsdf.inputs["Base Color"])
    dist = tree.nodes.new("ShaderNodeVectorMath")
    dist.operation = "LENGTH"
    tree.links.new(geo.outputs["Position"], dist.inputs[0])
    fade = tree.nodes.new("ShaderNodeMapRange")
    fade.inputs["From Min"].default_value, fade.inputs["From Max"].default_value = GROUND["fade"]
    fade.inputs["To Min"].default_value, fade.inputs["To Max"].default_value = 1.0, 0.0
    tree.links.new(dist.outputs["Value"], fade.inputs["Value"])
    clear, mix = tree.nodes.new("ShaderNodeBsdfTransparent"), tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(fade.outputs["Result"], mix.inputs[0])
    tree.links.new(clear.outputs[0], mix.inputs[1])
    tree.links.new(bsdf.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], out.inputs["Surface"])
    ground.data.materials.append(mat)
    return ground


def content_box(scene, cam, parts):
    """The parts' extent in the rendered frame, in pixels, top left origin."""
    return points_box(scene, cam, np.vstack([world_verts(o) for o in parts]))


def points_box(scene, cam, pts):
    """The points' extent in the rendered frame, in pixels, top left origin."""
    from bpy_extras.object_utils import world_to_camera_view

    pts = pts[::max(1, len(pts) // 20000)]
    uv = np.array([world_to_camera_view(scene, cam, Vector(q))[:2] for q in pts])
    w, h = scene.render.resolution_x, scene.render.resolution_y
    return [float(uv[:, 0].min() * w), float((1 - uv[:, 1].max()) * h),
            float(uv[:, 0].max() * w), float((1 - uv[:, 1].min()) * h)]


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

def place(args, pose, mat, as_recorded=False):
    """
    The pose's object; one out of reach (unless as_recorded) brought straight towards the
    eye to args.far across the floor and set down on it.
    """
    obj = add_object(args.scenes / f"{pose['object']}.npz", pose["obj_rot"], pose["obj_trans"], mat)
    if as_recorded or np.linalg.norm(pose["obj_trans"]) < OUT_OF_REACH_M:
        return obj
    bpy.context.view_layer.update()
    bottom = world_verts(obj)[:, 2].min()
    loc = obj.location.copy()
    k = args.far / np.hypot(loc.x, loc.y)
    obj.location = (loc.x * k, loc.y * k, loc.z + args.floor_z - bottom)
    return obj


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
    p.add_argument("--far", type=float, default=FLOOR_FAR_M,
                   help="metres across the floor an object out of reach is shown from the eye")
    args = script_args(p)
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((args.scenes / "hero.json").read_text(encoding="utf-8"))
    every = panels(spec)

    # The floor: just under the lowest hand or object within reach.
    fresh_scene(8)
    near = [place(args, pose, grey(args)) for _, pose, _ in every.values()
            if np.linalg.norm(pose["obj_trans"]) < OUT_OF_REACH_M]
    bpy.context.view_layer.update()
    lows = [world_verts(o)[:, 2].min() for o in near]
    lows += [skeleton_points(hand, spec["skeleton"])[:, 2].min() - spec["joint_radius"] for hand, _, _ in every.values()]
    args.floor_z = float(min(lows)) - GROUND["drop"]

    # One camera for all: fit to every panel's hand and object at once.
    points = []
    for hand, pose, _ in every.values():
        fresh_scene(8)
        parts = build(args, spec, hand, pose)
        bpy.context.view_layer.update()
        points.append(np.vstack([world_verts(o) for o in parts]))
    eye = np.zeros(3)
    target, fov = from_eye(np.vstack(points), eye, 1.0)
    floor_z = args.floor_z
    lowest = float(np.vstack(points)[:, 2].min())
    print(f"CAMERA fov {fov:.1f}; floor {-floor_z:.2f} m under the eye, the lowest point "
          f"{lowest - floor_z:+.3f} m off it", flush=True)
    boxes_path = args.out / "boxes.json"
    boxes = json.loads(boxes_path.read_text(encoding="utf-8")) if boxes_path.exists() else {}

    for name, (hand, pose, heat) in every.items():
        if args.panels and not any(name.startswith(x) for x in args.panels):
            continue
        scene = fresh_scene(args.samples)
        parts = build(args, spec, hand, pose, heat)
        cam = new_camera(scene, fov)
        look_at(cam, Vector(eye), target)
        ground = add_ground(floor_z)
        add_lights(LIGHTINGS[args.light])
        aspect = ASPECT.get(name, 1.0)
        scene.render.resolution_y = args.height
        scene.render.resolution_x = round(args.height * aspect)
        scene.render.filepath = str(args.out / f"{name}.png")
        bpy.context.view_layer.update()
        boxes[name] = content_box(scene, cam, parts)
        bpy.ops.render.render(write_still=True)
        ground.hide_render = True
        scene.render.filepath = str(args.out / f"{name}_content.png")
        bpy.ops.render.render(write_still=True)
        print(f"PANEL {name} -> {args.out / name}.png, _content.png", flush=True)
    boxes_path.write_text(json.dumps(boxes, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
