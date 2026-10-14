"""
The overview figure's renders (Demo 1): one transparent PNG per panel, from
core/export_hero.py's poses, for tools/compose_hero.py to lay out with its labels.

Runs inside Blender:
  blender -b --factory-startup --python render_hero.py -- --scenes <scenes_hero>
          --out <dir> [--panels oor ir a b crackerbox stapler] [--height 1400] [--samples 128]
          [--heat warm|violet] [--overlay] [--collect-frame own|shared] [--view panel|group az el]
writes <dir>/<panel>.png.

The panels, all as recorded (wrist at the origin, the world's axes):

  oor          the gesture out of reach: the hand half transparent, the mug a ghost
               where it stood, 1.5 m off
  ir           the grasp in reach: the hand solid, the mug at it, grey, its surface
               coloured by distance to the nearest hand joint (CONTACT); with --overlay
               the out-of-reach hand over it, wrist on wrist, thin and light
  a, b         the mug in two orientations and the grasp of each, the mug in its
               verdict's colour
  <object>     a fork object of b's session with the posture frozen at it: one brought
               within reach where it was held, solid; one turned down at a distance a
               ghost, turned as it was presented, FAR_GAP beyond where b's mug was held
               so it is clearly not in the hand

oor and ir are seen from one eye, so the hand stays where it is and the mug comes to it;
a and b share a direction and a distance, so their hands are to one scale, and the
fork's two likewise between themselves.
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
from bl_common import (Y_UP_TO_Z_UP, add_floor, add_lights, add_object, direction, fading, ramp_color,  # noqa: E402
                       fit_camera, look_at, material, new_camera, reset_scene, script_args,
                       world_verts)
from bl_hand import OBJECT_GHOST_ALPHA, add_skeleton, ghost_skeleton, skeleton_points  # noqa: E402
from org_style import BONE_HEX, GHOST_HEX, JOINT_HEX, OBJECT_HEX, VERDICT_HEX  # noqa: E402

# Where each group of panels is seen from, (azimuth, elevation) as bl_common.direction
# takes them (azimuth 180 is behind the participant, who faces +z), and the panels' width
# over height. The collection panels look over the hand at the mug out of reach, from
# `eye` metres off the hand, as the participant did, each zoomed to its own content
# (--collect-frame own) or both to the one frame that holds both; the compatibility
# panels are each fit at `fov` to their own hand and object, all at the one distance the
# largest needs; the fork's two likewise between themselves, square, to be shown
# smaller beside b.
GROUPS = dict(collect=dict(panels=("oor", "ir"), view=(190.0, 20.0), eye=0.55, aspect=0.8),
              compat=dict(panels=("a", "b"), view=(150.0, 30.0), fov=30.0, aspect=0.8),
              fork=dict(panels=("crackerbox", "stapler"), view=(150.0, 30.0), fov=30.0, aspect=1.0))
MARGIN = 1.08
FLOOR_GAP = 0.06  # the floor this far under the lowest thing in a panel
FAR_GAP = 0.15    # how far past the held mug an object turned down at a distance is shown
OOR_HAND_ALPHA = 0.45  # the hand out of reach: the gesture, not yet a grasp

# The contact colouring: each surface point by its distance to the nearest of the 21
# joints, full at near_cm and fading to the object's grey by far_cm. Joints sit inside
# the finger, so a finger resting on the surface leaves its joint ~1 cm off it.
CONTACT = dict(near_cm=1.0, far_cm=3.0)
HEAT_RAMPS = {
    "warm": ("#f0c75e", "#e0702e", "#b52a2a"),
    "violet": ("#d9b8e8", "#a65cc8", "#6a1f9a"),
}


def see_through(name, hex_color, roughness, alpha):
    """A material at a fixed opacity: bl_common.fading on a property no object has."""
    return fading(name, hex_color, roughness, "unset", alpha, alpha)


def hand_material(name, hex_color, roughness, alpha):
    return material(name, hex_color, roughness) if alpha >= 1 else see_through(name, hex_color, roughness, alpha)


def add_hand(hand, spec, alpha=1.0):
    mats = (hand_material(f"Joint{alpha}", JOINT_HEX, 0.3, alpha), hand_material(f"Bone{alpha}", BONE_HEX, 0.35, alpha))
    return add_skeleton(hand, spec["skeleton"], spec["joint_radius"], spec["bone_radius"], *mats)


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
    at far_cm and beyond, running along `ramp` to its last stop at near_cm. Returns the
    distances, in cm.
    """
    verts = world_verts(obj)
    joints = np.array(hand) @ np.array(Y_UP_TO_Z_UP).T
    d = np.linalg.norm(verts[:, None] - joints[None], axis=-1).min(axis=1) * 100
    heat = np.clip((CONTACT["far_cm"] - d) / (CONTACT["far_cm"] - CONTACT["near_cm"]), 0.0, 1.0)
    stops = (OBJECT_HEX, *ramp)
    lut = np.array([ramp_color(stops, x) for x in np.linspace(0.0, 1.0, 256)], np.float32)
    colors = lut[np.round(heat * 255).astype(int)]
    obj.data.color_attributes.new("contact", "FLOAT_COLOR", "POINT").data.foreach_set("color", colors.ravel())
    return d


def own_mesh(obj):
    """Give the object a mesh of its own, so per-vertex attributes are its alone."""
    obj.data = obj.data.copy()
    return obj


def ghost(name, hex_color):
    return see_through(name, hex_color, 0.55, OBJECT_GHOST_ALPHA)


def build(panel, spec, args):
    """The panel's hand and object; returns every visible part."""
    p, npz = spec["poses"], lambda name: args.scenes / f"{name}.npz"
    pose = p[panel]
    if panel == "oor":
        return add_hand(pose["hand"], spec, OOR_HAND_ALPHA) + [
            add_object(npz(pose["object"]), pose["obj_rot"], pose["obj_trans"], ghost("Ghost", OBJECT_HEX))]
    if panel == "ir":
        obj = own_mesh(add_object(npz(pose["object"]), pose["obj_rot"], pose["obj_trans"],
                                  heat_material()))
        bpy.context.view_layer.update()
        d = paint_heat(obj, pose["hand"], HEAT_RAMPS[args.heat])
        print(f"  contact: nearest joint {d.min():.2f} cm off the surface; "
              f"{(d < CONTACT['far_cm']).mean():.1%} of the vertices within {CONTACT['far_cm']:g} cm", flush=True)
        parts = add_hand(pose["hand"], spec) + [obj]
        if args.overlay:
            parts += ghost_skeleton(p["oor"]["hand"], spec, see_through("Residual", GHOST_HEX, 0.4, 0.6))
        return parts
    obj_mat = material(f"Verdict{panel}", VERDICT_HEX[pose["verdict"]], 0.55, 0.3)
    if pose["phase"] == "ir":
        return add_hand(pose["hand"], spec) + [add_object(npz(pose["object"]), pose["obj_rot"], pose["obj_trans"],
                                                          obj_mat)]
    # Turned down at a distance, so never at the hand: a ghost, turned as it was
    # presented, out where b's mug was held but FAR_GAP further on towards where it stood.
    obj = add_object(npz(pose["object"]), pose["obj_rot"], pose["obj_trans"], ghost("Ghost", VERDICT_HEX[pose["verdict"]]))
    mug = add_object(npz(p["b"]["object"]), p["b"]["obj_rot"], p["b"]["obj_trans"], obj_mat)
    bpy.context.view_layer.update()
    far = centre(obj)
    obj.location += Vector(centre(mug) + far / np.linalg.norm(far) * FAR_GAP - far)
    bpy.data.objects.remove(mug)
    return add_hand(pose["hand"], spec) + [obj]


def centre(obj):
    """The centre of the object's bounding box, in the world."""
    v = world_verts(obj)
    return (v.min(axis=0) + v.max(axis=0)) / 2


def points_of(parts):
    bpy.context.view_layer.update()
    return np.vstack([world_verts(o) for o in parts])


def fit_view(points, eye, aim, aspect, iterations=4):
    """
    From a fixed eye: the direction to look and the vertical field of view (degrees)
    that hold every point, centred. Starts looking at `aim`.
    """
    q = np.asarray(points) - np.asarray(eye)
    forward = np.asarray(aim) - np.asarray(eye)
    for _ in range(iterations):
        f = forward / np.linalg.norm(forward)
        r = np.cross(f, [0.0, 0.0, 1.0])
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        z = q @ f
        x, y = q @ r / z, q @ u / z
        cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
        forward = f + cx * r + cy * u
    half = max((y.max() - y.min()) / 2, (x.max() - x.min()) / 2 / aspect) / bl_common.SAFE_AREA * MARGIN
    return Vector(forward), math.degrees(2 * math.atan(half))


def fresh_scene(samples):
    scene = reset_scene(samples)
    bl_common._MESHES.clear()  # the reset took the meshes with it
    return scene


def framings(group, spec, args):
    """{panel: (camera position, look target, vertical fov)} for every panel of the group."""
    g = GROUPS[group]
    built = {}
    for name in g["panels"]:
        fresh_scene(8)
        parts = build(name, spec, args)
        built[name] = (points_of(parts), [centre(o) for o in parts if o.type == "MESH"])
    if "eye" in g:
        # One eye for both, behind the hand out of reach and looking past it at the mug.
        az, el = args.group_views.get(group, g["view"])
        hand = np.mean(skeleton_points(spec["poses"]["oor"]["hand"], spec["skeleton"]), axis=0)
        eye = Vector(hand) + direction(az, el) * g["eye"]
        if args.collect_frame == "shared":
            forward, fov = fit_view(np.vstack([pts for pts, _ in built.values()]), eye, Vector(hand),
                                    g["aspect"])
            return {name: (eye, eye + forward, fov) for name in g["panels"]}
        return {name: (eye, eye + forward, fov) for name, (pts, _) in built.items()
                for forward, fov in [fit_view(pts, eye, Vector(hand), g["aspect"])]}
    view = {name: args.views.get(name, args.group_views.get(group, g["view"])) for name in g["panels"]}
    fits = {name: fit_camera(pts, direction(*view[name]), g["fov"], g["aspect"])
            for name, (pts, _) in built.items()}
    distance = max(d for _, d in fits.values()) * MARGIN
    return {name: (target + direction(*view[name]) * distance, target, g["fov"])
            for name, (target, _) in fits.items()}


def render_group(group, spec, args):
    """Frame the group's panels together, then build and render each."""
    g = GROUPS[group]
    panels = [name for name in g["panels"] if name in args.panels]
    if not panels:
        return
    frames = framings(group, spec, args)
    for name in panels:
        eye, target, fov = frames[name]
        scene = fresh_scene(args.samples)
        scene.cycles.transparent_max_bounces = 32
        pts = points_of(build(name, spec, args))
        add_floor(float(pts[:, 2].min()) - FLOOR_GAP, (0.0, 0.0))
        cam = new_camera(scene, fov)
        look_at(cam, eye, target)
        az = math.degrees(math.atan2(*(np.array(Y_UP_TO_Z_UP.inverted() @ (eye - target))[[0, 2]])))
        add_lights(az)
        scene.render.resolution_y = args.height
        scene.render.resolution_x = round(args.height * g["aspect"])
        scene.render.filepath = str(args.out / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        print(f"PANEL {name}: camera {(eye - target).length:.2f} m off, fov {fov:.0f} deg -> "
              f"{scene.render.filepath}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panels", nargs="+", default=[n for g in GROUPS.values() for n in g["panels"]])
    p.add_argument("--height", type=int, default=1400)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--heat", choices=sorted(HEAT_RAMPS), default="warm")
    p.add_argument("--collect-frame", choices=("shared", "own"), default="own",
                   help="oor and ir in one frame, or each zoomed to its own from the same eye")
    p.add_argument("--overlay", action="store_true", help="the out-of-reach hand over the in-reach one")
    p.add_argument("--view", nargs=3, action="append", default=[], metavar=("PANEL", "AZ", "EL"),
                   help="see this panel, or every panel of this group, from elsewhere")
    args = script_args(p)
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    views = {name: (float(az), float(el)) for name, az, el in args.view}
    args.group_views = {k: v for k, v in views.items() if k in GROUPS}
    args.views = {k: v for k, v in views.items() if k not in GROUPS}
    args.out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((args.scenes / "hero.json").read_text(encoding="utf-8"))
    for group in GROUPS:
        render_group(group, spec, args)


if __name__ == "__main__":
    main()
