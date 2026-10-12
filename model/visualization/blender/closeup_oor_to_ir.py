"""
One cell going from out of reach to in reach, close up: the prototype of the overview
video's close-ups, rendered on its own.

Runs inside Blender:
  blender -b --factory-startup --python closeup_oor_to_ir.py -- --scenes <scenes_dir>
          --cell mug 2 --out <file.mp4> [--width 1280] [--samples 32] [--stills 0.5 2 4.5]

The beats, in seconds (BEATS):
  0   - 1     out of reach: the hand in its out-of-reach gesture, the object a ghost
              where it stood once within reach
  1   - 3     the hand moves into its in-reach grasp, leaving a ghost of the gesture
              behind, and the object turns solid
  3   - 4     the in-reach joints light up by how far each moved: tinted on the offset
              ramp (absolute, as in the paper's figure), and glowing by their share of
              this hand's largest offset, so the joints that moved most stand out
  4   - 6     hold, the camera still drifting round

The two postures are the cell's `hand_oor` and `hand` from export_grasp_scenes.py, wrist
on wrist by translation only, as the paper measures them. The moving hand is one mesh
with the in-reach posture as a shape key of the out-of-reach one, so each joint travels
in a straight line; bones stretch by at most a few millimetres on the way. Everything
that fades or lights is driven by a custom property on its object ("solid", "fade",
"lit"), read by the material, so the full stage can key 1710 cells the same way.

Cycles, opaque: the camera sees the page colour and the floor's shadow catcher lays the
shadows on it, so the frames come out as the stills look after compose().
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
import render_grasps as rg  # noqa: E402
from preview_camera_path import set_video_output  # noqa: E402
from org_style import (BONE_HEX, GHOST_HEX, GHOST_SCALE, JOINT_HEX, OBJECT_HEX,  # noqa: E402
                       OFFSET_MAX_CM, OFFSET_RAMP, SURFACE)

BEATS = dict(move=(1.0, 3.0), solid=(1.5, 3.0), ghost_in=(1.0, 1.5), light=(3.0, 4.0), end=6.0)
OBJECT_GHOST_ALPHA = 0.18  # the object out of reach: there, but not yet to be touched
RESIDUAL_ALPHA = 0.55      # the out-of-reach gesture left behind
GLOW_STRENGTH = 6.0        # emission at the joint that moved most
# Glow follows (offset / this hand's largest)^3: a joint that moved 70% as far as the
# furthest glows a third as bright, one at half an eighth. Relative, not on the ramp's
# absolute scale, which tops out at OFFSET_MAX_CM and would light every joint of a hand
# that moved a lot.
GLOW_POWER = 3.0
CAMERA = dict(orbit=(25.0, 50.0), elevation=22.0, fov=40.0, margin=1.15)


# --------------------------------------------------------------------------- look

def page_world(scene):
    """The world lights as render_grasps' does, but the camera sees the page colour."""
    tree = scene.world.node_tree
    light = tree.nodes["Background"]
    page = tree.nodes.new("ShaderNodeBackground")
    page.inputs["Color"].default_value = rg.hex_to_linear(SURFACE)
    path = tree.nodes.new("ShaderNodeLightPath")
    mix = tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    tree.links.new(light.outputs[0], mix.inputs[1])
    tree.links.new(page.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], tree.nodes["World Output"].inputs["Surface"])
    scene.render.film_transparent = False


def object_attr(tree, name):
    node = tree.nodes.new("ShaderNodeAttribute")
    node.attribute_type = "OBJECT"
    node.attribute_name = name
    return node.outputs["Fac"]


def fading(name, hex_color, roughness, prop, low, high):
    """A material whose opacity runs from `low` to `high` as the object's `prop` goes 0 to 1."""
    mat = rg.material(name, hex_color, roughness)
    tree = mat.node_tree
    bsdf, out = tree.nodes["Principled BSDF"], tree.nodes["Material Output"]
    clear = tree.nodes.new("ShaderNodeBsdfTransparent")
    opacity = tree.nodes.new("ShaderNodeMapRange")
    opacity.inputs["To Min"].default_value, opacity.inputs["To Max"].default_value = low, high
    tree.links.new(object_attr(tree, prop), opacity.inputs["Value"])
    mix = tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(opacity.outputs["Result"], mix.inputs[0])
    tree.links.new(clear.outputs[0], mix.inputs[1])
    tree.links.new(bsdf.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def lighting_joints():
    """
    The moving hand's joints: plain joint grey until the object's "lit" rises, then the
    'tint' attribute (the offset ramp) as base colour and as emission, at a strength of
    GLOW_STRENGTH times the vertex's 'glow' attribute.
    """
    mat = rg.material("JointLit", JOINT_HEX, 0.3)
    tree = mat.node_tree
    bsdf = tree.nodes["Principled BSDF"]
    lit = object_attr(tree, "lit")
    tint = tree.nodes.new("ShaderNodeAttribute")
    tint.attribute_name = "tint"
    glow = tree.nodes.new("ShaderNodeAttribute")
    glow.attribute_name = "glow"
    base = tree.nodes.new("ShaderNodeMix")
    base.data_type = "RGBA"
    # The Mix node keeps a socket of each type under one name; take the colour ones.
    a, b = (next(s for s in base.inputs if s.name == n and s.type == "RGBA") for n in ("A", "B"))
    result = next(s for s in base.outputs if s.type == "RGBA")
    a.default_value = rg.hex_to_linear(JOINT_HEX)
    tree.links.new(lit, base.inputs["Factor"])
    tree.links.new(tint.outputs["Color"], b)
    tree.links.new(result, bsdf.inputs["Base Color"])
    tree.links.new(tint.outputs["Color"], bsdf.inputs["Emission Color"])
    strength = tree.nodes.new("ShaderNodeMath")
    strength.operation = "MULTIPLY"
    tree.links.new(lit, strength.inputs[0])
    tree.links.new(glow.outputs["Fac"], strength.inputs[1])
    scaled = tree.nodes.new("ShaderNodeMath")
    scaled.operation = "MULTIPLY"
    scaled.inputs[1].default_value = GLOW_STRENGTH
    tree.links.new(strength.outputs[0], scaled.inputs[0])
    tree.links.new(scaled.outputs[0], bsdf.inputs["Emission Strength"])
    return mat


# --------------------------------------------------------------------------- cell

def moving_hand(cell, spec, mats):
    """The hand as two meshes keyed from the out-of-reach posture to the in-reach one."""
    oor = rg.skeleton_transforms(cell["hand_oor"], spec["skeleton"], spec["joint_radius"], spec["bone_radius"])
    ir = rg.skeleton_transforms(cell["hand"], spec["skeleton"], spec["joint_radius"], spec["bone_radius"])
    objs = []
    for kind, name, k, mat in (("sphere", "Joints", 0, mats["joint"]), ("cylinder", "Bones", 1, mats["bone"])):
        mesh = rg.instanced_mesh(name, kind, oor[k])
        target = rg.instanced_mesh(name + "IR", kind, ir[k])
        co = np.empty(len(target.vertices) * 3)
        target.vertices.foreach_get("co", co)
        bpy.data.meshes.remove(target)
        if kind == "sphere":
            n = len(rg.template("sphere")[0])
            ramp = [rg.ramp_color(OFFSET_RAMP, cm / OFFSET_MAX_CM) for cm in cell["offset_cm"]]
            glow = [(cm / max(cell["offset_cm"])) ** GLOW_POWER for cm in cell["offset_cm"]]
            mesh.color_attributes.new("tint", "FLOAT_COLOR", "POINT").data.foreach_set(
                "color", np.repeat(np.asarray(ramp, np.float32), n, axis=0).ravel())
            mesh.attributes.new("glow", "FLOAT", "POINT").data.foreach_set(
                "value", np.repeat(np.asarray(glow, np.float32), n))
        obj = rg.link_mesh(name, mesh, mat)
        obj.shape_key_add(name="OOR")
        obj.shape_key_add(name="IR").data.foreach_set("co", co)
        objs.append(obj)
    return objs


def residual_hand(cell, spec, mats):
    """The out-of-reach gesture left behind: thin, as row_pose_gap's ghost, and fading in."""
    return rg.add_skeleton(cell["hand_oor"], spec["skeleton"], spec["joint_radius"] * GHOST_SCALE,
                           spec["bone_radius"] * GHOST_SCALE, mats["residual"], mats["residual"])


def find_cell(spec, object_name, row):
    for column in spec["columns"]:
        if column["object"] == object_name:
            for cell in column["cells"]:
                if cell["row"] == row:
                    return column, cell
    sys.exit(f"no cell {object_name} row {row} in this scene")


# --------------------------------------------------------------------------- keys

def key_prop(obj, prop, frames_values):
    for frame, value in frames_values:
        obj[prop] = value
        obj.keyframe_insert(f'["{prop}"]', frame=frame)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--cell", nargs=2, metavar=("OBJECT", "ROW"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--stills", nargs="+", type=float, help="render only these seconds, as PNGs")
    args = p.parse_args(argv)
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    spec = json.loads((args.scenes / "scene.json").read_text(encoding="utf-8"))
    column, cell = find_cell(spec, args.cell[0], int(args.cell[1]))

    scene = rg.reset_scene(args.samples)
    page_world(scene)
    mats = dict(obj=fading("ObjectGhost", OBJECT_HEX, 0.55, "solid", OBJECT_GHOST_ALPHA, 1.0),
                joint=lighting_joints(), bone=rg.material("Bone", BONE_HEX, 0.35),
                residual=fading("Residual", GHOST_HEX, 0.4, "fade", 0.0, RESIDUAL_ALPHA))
    obj = rg.add_object(args.scenes / f"{column['object']}.npz", cell["obj_rot"], cell["obj_trans"], mats["obj"])
    hand = moving_hand(cell, spec, mats)
    residual = residual_hand(cell, spec, mats)
    lift = -rg.world_verts(obj)[:, 2].min()
    for o in (obj, *hand, *residual):
        o.location.z += lift
    rg.add_floor(-rg.FLOOR_DROP, (0.0, 0.0))

    fps = args.fps
    f = lambda t: round(t * fps) + 1  # noqa: E731
    (m0, m1), (s0, s1), (g0, g1), (l0, l1) = BEATS["move"], BEATS["solid"], BEATS["ghost_in"], BEATS["light"]
    for o in hand:
        key = o.data.shape_keys.key_blocks["IR"]
        for t, v in ((m0, 0.0), (m1, 1.0)):
            key.value = v
            key.keyframe_insert("value", frame=f(t))
    key_prop(obj, "solid", ((f(s0), 0.0), (f(s1), 1.0)))
    for o in residual:
        key_prop(o, "fade", ((f(g0), 0.0), (f(g1), 1.0)))
    key_prop(hand[0], "lit", ((f(l0), 0.0), (f(l1), 1.0)))

    # The camera drifts round the cell at one distance: the furthest any moment of the
    # drift needs to hold the object and both hands.
    bpy.context.view_layer.update()
    points = np.vstack([rg.world_verts(o) for o in (obj, *hand, *residual)])
    points = np.vstack([points, rg.skeleton_points(cell["hand"], spec["skeleton"]) + [0, 0, lift]])
    azimuth = spec["camera"]["azimuth"]
    aspect = 16 / 9
    orbits = np.linspace(*CAMERA["orbit"], 9)
    fits = [rg.fit_camera(points, rg.direction(azimuth + o, CAMERA["elevation"]), CAMERA["fov"], aspect) for o in orbits]
    target = Vector(np.mean([np.array(t) for t, _ in fits], axis=0))
    distance = max(d for _, d in fits) * CAMERA["margin"]
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.sensor_fit = "VERTICAL"
    cam.data.angle_y = math.radians(CAMERA["fov"])
    cam.data.clip_start = 0.01
    n = f(BEATS["end"])
    for frame in range(1, n + 1):
        s = (frame - 1) / (n - 1)
        orbit = CAMERA["orbit"][0] + (CAMERA["orbit"][1] - CAMERA["orbit"][0]) * (3 * s * s - 2 * s ** 3)
        rg.look_at(cam, target + rg.direction(azimuth + orbit, CAMERA["elevation"]) * distance, target)
        cam.keyframe_insert("location", frame=frame)
        cam.keyframe_insert("rotation_euler", frame=frame)
    rg.add_lights(azimuth + float(np.mean(CAMERA["orbit"])))

    scene.render.resolution_x, scene.render.resolution_y = args.width, round(args.width / aspect)
    scene.frame_start, scene.frame_end = 1, n
    print(f"CELL {column['object']} row {cell['row']}: offsets mean "
          f"{np.mean(cell['offset_cm'][1:]):.2f} cm; camera {distance:.2f} m away", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.stills:
        for t in args.stills:
            scene.frame_set(f(t))
            scene.render.filepath = str(args.out.with_name(f"{args.out.stem}_t{t:04.1f}.png"))
            bpy.ops.render.render(write_still=True)
            print(f"STILL t={t:g}s", flush=True)
    else:
        set_video_output(scene, args.out, fps)
        bpy.ops.render.render(animation=True)
        print(f"RENDERED {n} frames -> {args.out}", flush=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.out.with_suffix(".blend")), compress=True)


if __name__ == "__main__":
    main()
