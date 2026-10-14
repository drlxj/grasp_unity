"""
The overview figure's renders (Demo 1): one transparent PNG per panel, from
core/export_hero.py's poses, for tools/compose_hero.py to lay out.

Runs inside Blender:
  blender -b --factory-startup --python render_hero.py -- --scenes <scenes_hero>
          --out <dir> [--panels row0 gesture1 ...] [--height 900] [--samples 128]
          [--heat warm|violet] [--view row0 az el] ...
writes <dir>/<panel>.png, every panel CELL_ASPECT wide to 1 tall.

The panels, all as recorded (wrist at the origin, the world's axes), no floor:

  row<k>_oor      out of reach: the gesture, the hand half transparent, the object a
                  ghost where it would be held (wrist on wrist with the grasp)
  row<k>_ir       in reach: the grasp, the hand solid, the object grey, its surface
                  coloured by distance to the nearest hand joint (CONTACT)
  gesture<g>      the session's target grasp, hand and object grey
  gesture<g>_ok   the posture frozen at a replacement object accepted, the object in
  gesture<g>_no   its verdict's colour; one never brought within reach is a ghost,
                  turned as it was presented, FAR_GAP beyond where the session's object
                  was held, so it is clearly not in the hand

A row's two panels are seen from one camera, so the hand changes in place. Every panel
is fit so its hand and object fill about FILL of the frame.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bl_common  # noqa: E402
from bl_common import (SAFE_AREA, Y_UP_TO_Z_UP, add_lights, add_object, direction, fading, fit_camera,  # noqa: E402
                       look_at, material, new_camera, ramp_color, reset_scene, script_args, world_verts)
from bl_hand import add_skeleton  # noqa: E402
from org_style import BONE_HEX, JOINT_HEX, OBJECT_HEX, VERDICT_HEX  # noqa: E402

CELL_ASPECT = 1.4
FILL = 0.70           # share of the frame's limiting dimension the hand and object span
FOV = 30.0
# Where each row and each gesture is seen from, (azimuth, elevation) as
# bl_common.direction takes them: azimuth 180 is behind the participant, who faces +z.
DEFAULT_VIEW = (150.0, 30.0)
VIEWS = dict(row0=(100.0, 30.0))  # the bottle: from 150 the hand hides the contact
FAR_GAP = 0.15        # how far past the held object one turned down at a distance is shown
OOR_HAND_ALPHA = 0.45  # the hand out of reach: the gesture, not yet a grasp
GHOST_ALPHA = 0.3     # an object out of reach

# The contact colouring: each surface point by its distance to the nearest of the 21
# joints, full at near_cm and fading to the object's grey by far_cm. Joints sit inside
# the finger, so a finger resting on the surface leaves its joint ~1 cm off it.
CONTACT = dict(near_cm=1.0, far_cm=3.0)
HEAT_RAMPS = {
    "warm": ("#f0c75e", "#e0702e", "#b52a2a"),
    "violet": ("#d9b8e8", "#a65cc8", "#6a1f9a"),
}


# --------------------------------------------------------------------------- look

def see_through(name, hex_color, roughness, alpha):
    """A material at a fixed opacity: bl_common.fading on a property no object has."""
    return fading(name, hex_color, roughness, "unset", alpha, alpha)


def add_hand(hand, spec, alpha=1.0):
    def mat(name, hex_color, roughness):
        return material(name, hex_color, roughness) if alpha >= 1 else see_through(name, hex_color, roughness, alpha)
    return add_skeleton(hand, spec["skeleton"], spec["joint_radius"], spec["bone_radius"],
                        mat("Joint", JOINT_HEX, 0.3), mat("Bone", BONE_HEX, 0.35))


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

def centre(obj):
    """The centre of the object's bounding box, in the world."""
    v = world_verts(obj)
    return (v.min(axis=0) + v.max(axis=0)) / 2


def place(scenes, pose, mat):
    return add_object(scenes / f"{pose['object']}.npz", pose["obj_rot"], pose["obj_trans"], mat)


def panels(spec):
    """{panel name: (camera group, builder)} for every panel the scene holds."""
    out = {}
    for k, row in enumerate(spec["rows"]):
        out[f"row{k}_oor"] = (f"row{k}", lambda a, r=row: build_oor(a, spec, r))
        out[f"row{k}_ir"] = (f"row{k}", lambda a, r=row: build_ir(a, spec, r))
    for g, gesture in enumerate(spec["gestures"]):
        out[f"gesture{g}"] = (f"gesture{g}", lambda a, s=gesture: build_gesture(a, spec, s))
        for key in ("ok", "no"):
            out[f"gesture{g}_{key}"] = (f"gesture{g}", lambda a, s=gesture, k=key: build_outcome(a, spec, s, s[k]))
    return out


def build_oor(args, spec, row):
    return add_hand(row["hand_oor"], spec, OOR_HAND_ALPHA) + [
        place(args.scenes, row, see_through("Ghost", OBJECT_HEX, 0.55, GHOST_ALPHA))]


def build_ir(args, spec, row):
    obj = place(args.scenes, row, heat_material())
    obj.data = obj.data.copy()  # the colours are this object's alone
    bpy.context.view_layer.update()
    d = paint_heat(obj, row["hand"], HEAT_RAMPS[args.heat])
    print(f"  contact on the {row['object']}: nearest joint {d.min():.2f} cm off the surface", flush=True)
    return add_hand(row["hand"], spec) + [obj]


def build_gesture(args, spec, gesture):
    return add_hand(gesture["hand"], spec) + [place(args.scenes, gesture, material("Object", OBJECT_HEX, 0.55, 0.3))]


def build_outcome(args, spec, gesture, outcome):
    color = VERDICT_HEX[outcome["verdict"]]
    if outcome["reached"]:
        return add_hand(outcome["hand"], spec) + [place(args.scenes, outcome, material("Verdict", color, 0.55, 0.3))]
    obj = place(args.scenes, outcome, see_through("Ghost", color, 0.55, GHOST_ALPHA))
    held = place(args.scenes, gesture, material("Held", OBJECT_HEX, 0.55))
    bpy.context.view_layer.update()
    far = centre(obj)
    obj.location += Vector(centre(held) + far / np.linalg.norm(far) * FAR_GAP - far)
    bpy.data.objects.remove(held)
    return add_hand(outcome["hand"], spec) + [obj]


# --------------------------------------------------------------------------- render

def fresh_scene(samples):
    scene = reset_scene(samples)
    bl_common._MESHES.clear()  # the reset took the meshes with it
    return scene


def points_of(parts):
    bpy.context.view_layer.update()
    return np.vstack([world_verts(o) for o in parts])


def view_of(args, group):
    return args.views.get(group, VIEWS.get(group, DEFAULT_VIEW))


def framings(names, every, args):
    """
    {panel: (camera position, target)}: a row's two panels one camera fit to both, every
    other panel its own, each so its content spans FILL of the frame.
    """
    out = {}
    for name in names:
        group = every[name][0]
        members = [n for n, (g, _) in every.items() if g == group] if group.startswith("row") else [name]
        pts = []
        for member in members:
            fresh_scene(8)
            pts.append(points_of(every[member][1](args)))
        view = direction(*view_of(args, group))
        target, distance = fit_camera(np.vstack(pts), view, FOV, CELL_ASPECT)
        out[name] = (target + view * distance * SAFE_AREA / FILL, target)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panels", nargs="+", help="every panel whose name starts with one of these")
    p.add_argument("--height", type=int, default=900)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--heat", choices=sorted(HEAT_RAMPS), default="warm")
    p.add_argument("--view", nargs=3, action="append", default=[], metavar=("GROUP", "AZ", "EL"),
                   help="see a row (row0 ..) or a gesture (gesture0 ..) from elsewhere")
    args = script_args(p)
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    args.views = {group: (float(az), float(el)) for group, az, el in args.view}
    args.out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((args.scenes / "hero.json").read_text(encoding="utf-8"))
    every = panels(spec)
    names = [n for n in every if not args.panels or any(n.startswith(x) for x in args.panels)]
    cameras = framings(names, every, args)
    for name in names:
        eye, target = cameras[name]
        scene = fresh_scene(args.samples)
        scene.cycles.transparent_max_bounces = 32
        every[name][1](args)
        look_at(new_camera(scene, FOV), eye, target)
        add_lights(view_of(args, every[name][0])[0])
        scene.render.resolution_y = args.height
        scene.render.resolution_x = round(args.height * CELL_ASPECT)
        scene.render.filepath = str(args.out / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        print(f"PANEL {name} -> {scene.render.filepath}", flush=True)


if __name__ == "__main__":
    main()
