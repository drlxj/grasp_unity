"""
One session's frozen posture meeting its replacement objects, close up: the prototype
of the overview video's compatibility segment, rendered on its own to judge its pace.

Runs inside Blender:
  blender -b --factory-startup --python closeup_swap.py -- --scenes <scenes_all>
          --out <file.mp4> [--turn 5] [--width 1280] [--samples 32] [--stills 2 5 9]

The cell starts as the grid shows it, the session's own object in the hand. Then each
replacement (core.picks.SWAPS, in core.picks.OUTCOMES' order) takes
one turn of --turn seconds, its beats as shares of the turn (TURN):

  in      the last object fades out; the replacement fades in as a ghost, standing where
          the session's object stood, turned as it was presented out of reach
  far     the judgement made at a distance pops up over the cell, in ink
  reach   if it was brought within reach: it moves to where it was held, turns solid
          and takes its outcome's colour, the hand settling into the posture frozen
          then; if not, the ghost takes the outcome's colour where it stands
  near    the judgement in reach replaces the first, in the outcome's colour (one
          turned down at a distance keeps its cross, now coloured)
  out     everything of this turn fades

and after the last, the session's own object comes back. Replacements are placed as
export_grasp_scenes gives them: held poses relative to a wrist on the cell's in-reach
wrist, by translation only, as the out-of-reach hand is.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_grasps as rg  # noqa: E402
from closeup_oor_to_ir import OBJECT_GHOST_ALPHA, object_attr, page_world  # noqa: E402
from preview_camera_path import set_video_output  # noqa: E402
from org_style import BONE_HEX, INK, JOINT_HEX, OBJECT_HEX, VERDICT_HEX  # noqa: E402

INTRO, OUTRO = 1.0, 1.0  # seconds of the cell as the grid shows it, before and after
# A turn's beats, as shares of it: (start, end).
TURN = dict(fade_in=(0.0, 0.1), far=(0.1, 0.16), reach=(0.36, 0.6), near=(0.6, 0.66), fade_out=(0.9, 1.0))
MARK = dict(size=0.045, above=0.05, pop=0.7)  # metres; above the cell's top; scale it pops from
CAMERA = dict(orbit=(-75.0, -60.0), elevation=25.0, fov=40.0, margin=1.15)


# --------------------------------------------------------------------------- look

def shown_material(name, hex_from, hex_to=None, roughness=0.55):
    """
    An object that fades: opacity = "shown" x (OBJECT_GHOST_ALPHA .. 1 as "solid" goes
    0 .. 1), base colour from hex_from to hex_to as "tint" goes 0 .. 1 -- all three
    custom properties of the object.
    """
    mat = rg.material(name, hex_from, roughness, 0.3)
    tree = mat.node_tree
    bsdf, out = tree.nodes["Principled BSDF"], tree.nodes["Material Output"]
    if hex_to:
        mix = tree.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        a, b = (next(s for s in mix.inputs if s.name == n and s.type == "RGBA") for n in ("A", "B"))
        a.default_value, b.default_value = rg.hex_to_linear(hex_from), rg.hex_to_linear(hex_to)
        tree.links.new(object_attr(tree, "tint"), mix.inputs["Factor"])
        tree.links.new(next(s for s in mix.outputs if s.type == "RGBA"), bsdf.inputs["Base Color"])
    solid = tree.nodes.new("ShaderNodeMapRange")
    solid.inputs["To Min"].default_value = OBJECT_GHOST_ALPHA
    tree.links.new(object_attr(tree, "solid"), solid.inputs["Value"])
    opacity = tree.nodes.new("ShaderNodeMath")
    opacity.operation = "MULTIPLY"
    tree.links.new(solid.outputs["Result"], opacity.inputs[0])
    tree.links.new(object_attr(tree, "shown"), opacity.inputs[1])
    clear, mix_shader = tree.nodes.new("ShaderNodeBsdfTransparent"), tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(opacity.outputs[0], mix_shader.inputs[0])
    tree.links.new(clear.outputs[0], mix_shader.inputs[1])
    tree.links.new(bsdf.outputs[0], mix_shader.inputs[2])
    tree.links.new(mix_shader.outputs[0], out.inputs["Surface"])
    return mat


def mark_material(hex_color):
    """A flat glyph in exactly this colour (emission under the Standard view), fading by "shown"."""
    mat = bpy.data.materials.new("Mark")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.remove(tree.nodes["Principled BSDF"])
    glow = tree.nodes.new("ShaderNodeEmission")
    glow.inputs["Color"].default_value = rg.hex_to_linear(hex_color)
    clear, mix = tree.nodes.new("ShaderNodeBsdfTransparent"), tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(object_attr(tree, "shown"), mix.inputs[0])
    tree.links.new(clear.outputs[0], mix.inputs[1])
    tree.links.new(glow.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
    return mat


# --------------------------------------------------------------------------- scene

def placed(npz, rot, trans, mat, lift):
    """An object at its cell pose, lifted with the cell, carrying its own material."""
    obj = rg.add_object(npz, rot, trans, mat)
    obj.material_slots[0].link = "OBJECT"  # add_object gives it to the shared mesh
    obj.material_slots[0].material = mat
    obj.location.z += lift
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = obj.matrix_world.to_quaternion()
    return obj


def standing(obj):
    """Lowered or raised so its bottom is on the cell's floor (z = 0), as the cell's object is."""
    bpy.context.view_layer.update()
    obj.location.z -= rg.world_verts(obj)[:, 2].min()


def hand_with_keys(cell, spec, replacements, mats):
    """The cell's in-reach hand, with each replacement's frozen posture as a shape key."""
    sk, jr, br = spec["skeleton"], spec["joint_radius"], spec["bone_radius"]
    base = rg.skeleton_transforms(cell["hand"], sk, jr, br)
    objs = []
    for k, (kind, name, mat) in enumerate((("sphere", "Joints", mats["joint"]), ("cylinder", "Bones", mats["bone"]))):
        obj = rg.link_mesh(name, rg.instanced_mesh(name, kind, base[k]), mat)
        obj.shape_key_add(name="Cell")
        for i, rep in enumerate(replacements):
            if "hand" in rep:
                target = rg.instanced_mesh("tmp", kind, rg.skeleton_transforms(rep["hand"], sk, jr, br)[k])
                co = np.empty(len(target.vertices) * 3)
                target.vertices.foreach_get("co", co)
                bpy.data.meshes.remove(target)
                obj.shape_key_add(name=f"rep{i}").data.foreach_set("co", co)
        objs.append(obj)
    return objs


def add_mark(text, hex_color, font, at, camera):
    curve = bpy.data.curves.new("Mark", "FONT")
    curve.body, curve.font, curve.size = text, font, MARK["size"]
    curve.align_x, curve.align_y = "CENTER", "CENTER"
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

    def shape(self, objs, key, *times_values):
        for o in objs:
            block = o.data.shape_keys.key_blocks[key]
            for t, v in times_values:
                block.value = v
                block.keyframe_insert("value", frame=self.frame(t))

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
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--swap", type=int, default=0, help="which of the scene's swap sessions")
    p.add_argument("--turn", type=float, default=5.0, help="seconds per replacement object")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--stills", nargs="+", type=float, help="render only these seconds, as PNGs")
    args = p.parse_args(argv)
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    spec = json.loads((args.scenes / "scene.json").read_text(encoding="utf-8"))
    swap = spec["swaps"][args.swap]
    reps = swap["replacements"]
    column = next(c for c in spec["columns"] if c["object"] == swap["object"])
    cell = next(c for c in column["cells"] if c["row"] == swap["row"])

    scene = rg.reset_scene(args.samples)
    scene.cycles.transparent_max_bounces = 64  # ghosts seen through ghosts
    page_world(scene)
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    mats = dict(joint=rg.material("Joint", JOINT_HEX, 0.3), bone=rg.material("Bone", BONE_HEX, 0.35))
    own = rg.add_object(args.scenes / f"{swap['object']}.npz", cell["obj_rot"], cell["obj_trans"],
                        shown_material("Own", OBJECT_HEX))
    lift = -rg.world_verts(own)[:, 2].min()
    own.location.z += lift
    hand = hand_with_keys(cell, spec, reps, mats)
    for o in hand:
        o.location.z += lift
    rg.add_floor(-rg.FLOOR_DROP, (0.0, 0.0))

    # Each replacement: one object, keyed from its far pose to its held one (if any).
    objs, poses = [], []
    for i, rep in enumerate(reps):
        obj = placed(args.scenes / f"{rep['object']}.npz", rep["obj_rot_oor"], rep["obj_trans_oor"],
                     shown_material(f"Rep{i}", OBJECT_HEX, VERDICT_HEX[rep["verdict"]]), lift)
        standing(obj)
        far = (obj.location.copy(), obj.rotation_quaternion.copy())
        near = None
        if "obj_rot" in rep:
            m = rg.Y_UP_TO_Z_UP.to_4x4() @ Matrix([[*r, t] for r, t in zip(rep["obj_rot"], rep["obj_trans"])] + [[0, 0, 0, 1]])
            loc, rot, _ = m.decompose()
            loc.z += lift
            if rot.dot(far[1]) < 0:  # the short way round
                rot.negate()
            near = (loc, rot)
            obj.location, obj.rotation_quaternion = loc, rot
        objs.append(obj)
        poses.append((far, near))

    # Frame the cell, every replacement at both its poses, and the marks over them.
    bpy.context.view_layer.update()
    points = [rg.world_verts(o) for o in (own, *hand)]
    for obj, (far, near) in zip(objs, poses):
        for pose in (far, near):
            if pose:
                obj.location, obj.rotation_quaternion = pose
                bpy.context.view_layer.update()
                points.append(rg.world_verts(obj))
    points = np.vstack(points)
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    mark_at = Vector((centre[0], centre[1], points[:, 2].max() + MARK["above"]))
    points = np.vstack([points, np.array(mark_at)[None] + [[0, 0, MARK["size"]], [0, 0, -MARK["size"]]]])

    keys = Keys(args.fps)
    T = args.turn
    turns = [INTRO + i * T for i in range(len(reps))]
    end = turns[-1] + T + OUTRO
    at = lambda i, beat, k=0: turns[i] + TURN[beat][k] * T  # noqa: E731
    keys.prop(own, "solid", (0.0, 1.0))
    keys.visible(own, (0.0, at(0, "fade_in", 1)), (at(len(reps) - 1, "fade_out"), end))
    keys.prop(own, "shown", (0.0, 1.0), (at(0, "fade_in"), 1.0), (at(0, "fade_in", 1), 0.0),
              (at(len(reps) - 1, "fade_out"), 0.0), (at(len(reps) - 1, "fade_out", 1), 1.0))
    font = bpy.data.fonts.load(spec["mark_font"])
    for i, (rep, obj, (far, near)) in enumerate(zip(reps, objs, poses)):
        r0, r1 = at(i, "reach"), at(i, "reach", 1)
        keys.visible(obj, (at(i, "fade_in"), at(i, "fade_out", 1)))
        keys.prop(obj, "shown", (0.0, 0.0), (at(i, "fade_in"), 0.0), (at(i, "fade_in", 1), 1.0),
                  (at(i, "fade_out"), 1.0), (at(i, "fade_out", 1), 0.0))
        keys.prop(obj, "tint", (0.0, 0.0), (r0, 0.0), (r1, 1.0))
        keys.prop(obj, "solid", (0.0, 0.0), (r0, 0.0), (r1, 1.0 if near else 0.0))
        keys.pose(obj, 0.0, *far)
        keys.pose(obj, r0, *far)
        if near:
            keys.pose(obj, r1, *near)
            keys.shape(hand, f"rep{i}", (0.0, 0.0), (r0, 0.0), (r1, 1.0),
                       (at(i, "fade_out"), 1.0), (at(i, "fade_out", 1), 0.0))
        far_mark = add_mark(rep["oor_mark"], INK, font, mark_at, cam)
        keys.pop(far_mark, at(i, "far"), at(i, "near"))
        near_mark = add_mark(rep["ir_mark"] or rep["oor_mark"], VERDICT_HEX[rep["verdict"]], font, mark_at, cam)
        keys.pop(near_mark, at(i, "near"), at(i, "fade_out", 1))
        print(f"TURN {i}: {rep['object']:<15} {rep['verdict']:<18} {turns[i]:.1f}-{turns[i] + T:.1f}s", flush=True)

    azimuth = spec["camera"]["azimuth"]
    aspect = 16 / 9
    orbits = np.linspace(*CAMERA["orbit"], 9)
    fits = [rg.fit_camera(points, rg.direction(azimuth + o, CAMERA["elevation"]), CAMERA["fov"], aspect)
            for o in orbits]
    target = Vector(np.mean([np.array(t) for t, _ in fits], axis=0))
    distance = max(d for _, d in fits) * CAMERA["margin"]
    cam.data.sensor_fit = "VERTICAL"
    cam.data.angle_y = math.radians(CAMERA["fov"])
    cam.data.clip_start = 0.01
    n = keys.frame(end)
    for frame in range(1, n + 1):
        s = (frame - 1) / (n - 1)
        orbit = CAMERA["orbit"][0] + (CAMERA["orbit"][1] - CAMERA["orbit"][0]) * (3 * s * s - 2 * s ** 3)
        rg.look_at(cam, target + rg.direction(azimuth + orbit, CAMERA["elevation"]) * distance, target)
        cam.keyframe_insert("location", frame=frame)
        cam.keyframe_insert("rotation_euler", frame=frame)
    rg.add_lights(azimuth + float(np.mean(CAMERA["orbit"])))

    scene.render.resolution_x, scene.render.resolution_y = args.width, round(args.width / aspect)
    scene.frame_start, scene.frame_end = 1, n
    print(f"SWAP {swap['object']} row {swap['row']}: {len(reps)} turns of {T:g}s, {end:.1f}s in all; "
          f"camera {distance:.2f} m away", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.stills:
        for t in args.stills:
            scene.frame_set(keys.frame(t))
            scene.render.filepath = str(args.out.with_name(f"{args.out.stem}_t{t:04.1f}.png"))
            bpy.ops.render.render(write_still=True)
            print(f"STILL t={t:g}s", flush=True)
    else:
        set_video_output(scene, args.out, args.fps)
        bpy.ops.render.render(animation=True)
        print(f"RENDERED {n} frames -> {args.out}", flush=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.out.with_suffix(".blend")), compress=True)


if __name__ == "__main__":
    main()
