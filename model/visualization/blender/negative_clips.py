"""
The negatives close-ups (Demo 3): one session's frozen posture, one short clip per
object it met, every clip from the same camera and of the same length, so they can be
laid side by side. Clip 0 is the posture's own object, the one it was formed for, as
the reference; the rest are the replacements (core.picks.SWAPS, in its order).

Runs inside Blender, one clip per run:
  blender -b --factory-startup --python negative_clips.py -- --scenes <scenes_all>
          --clip 0 --out <dir/negatives.mp4> [--turn 5] [--aspect 1] [--width 720]
          [--samples 32] [--orbit 100 125] [--stills 1 3 5]
writes <dir>/negatives_<clip>_<object>.mp4 (or .png stills).

A clip, its beats as closeup_swap.TURN's shares of --turn seconds after a short lead:
the object fades in as a ghost, standing where the session's own object stood and
turned as it was presented out of reach; the judgement made at a distance pops up over
it, in ink; if it was brought within reach it moves to where it was held, turns solid
and takes its outcome's colour, the hand settling into the posture frozen then (if not,
the ghost takes the colour where it stands); the judgement in reach replaces the first,
in the outcome's colour. Then it holds to the end.

The camera frames every clip's object at both its poses, so all clips share one shot,
from the side that shows the whole hand and the object beside it (--orbit).
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bl_common import (FLOOR_DROP, Y_UP_TO_Z_UP, add_floor, add_lights, add_object, drift,  # noqa: E402
                       material, new_camera, page_world, reset_scene, script_args, video_args,
                       world_verts, write_output)
from closeup_swap import MARK, TURN, Keys, add_mark, hand_with_keys, placed, shown_material, standing  # noqa: E402
from org_style import BONE_HEX, INK, JOINT_HEX, OBJECT_HEX, VERDICT_HEX  # noqa: E402

LEAD, HOLD = 0.5, 1.0  # seconds before a clip's object appears, and after its last beat
FOV, MARGIN, ELEVATION = 40.0, 1.15, 25.0


def entries(swap):
    """The objects the session's posture met, in clip order: its own one first."""
    return ([swap["own"]] if "own" in swap else []) + swap["replacements"]


def build(args, spec, swap):
    """The cell's hand and every clip's object at its far pose; returns them and the framing points."""
    column = next(c for c in spec["columns"] if c["object"] == swap["object"])
    cell = next(c for c in column["cells"] if c["row"] == swap["row"])
    reps = entries(swap)
    mats = dict(joint=material("Joint", JOINT_HEX, 0.3), bone=material("Bone", BONE_HEX, 0.35))
    # The cell's own object, only to find the cell's floor; it is no clip's.
    probe = add_object(args.scenes / f"{swap['object']}.npz", cell["obj_rot"], cell["obj_trans"],
                       material("Probe", OBJECT_HEX, 0.5))
    lift = -world_verts(probe)[:, 2].min()
    bpy.data.objects.remove(probe)
    hand = hand_with_keys(cell, spec, reps, mats)
    for o in hand:
        o.location.z += lift
    add_floor(-FLOOR_DROP, (0.0, 0.0))

    objs, poses = [], []
    for i, rep in enumerate(reps):
        obj = placed(args.scenes / f"{rep['object']}.npz", rep["obj_rot_oor"], rep["obj_trans_oor"],
                     shown_material(f"Clip{i}", OBJECT_HEX, VERDICT_HEX[rep["verdict"]]), lift)
        standing(obj)
        far = (obj.location.copy(), obj.rotation_quaternion.copy())
        near = None
        if "obj_rot" in rep:
            m = Y_UP_TO_Z_UP.to_4x4() @ Matrix([[*r, t] for r, t in zip(rep["obj_rot"], rep["obj_trans"])]
                                               + [[0, 0, 0, 1]])
            loc, rot, _ = m.decompose()
            loc.z += lift
            if rot.dot(far[1]) < 0:  # the short way round
                rot.negate()
            near = (loc, rot)
        objs.append(obj)
        poses.append((far, near))

    bpy.context.view_layer.update()
    points = [world_verts(o) for o in hand]
    for obj, (far, near) in zip(objs, poses):
        for pose in (far, near):
            if pose:
                obj.location, obj.rotation_quaternion = pose
                bpy.context.view_layer.update()
                points.append(world_verts(obj))
    points = np.vstack(points)
    centre = (points.min(axis=0) + points.max(axis=0)) / 2
    mark_at = Vector((centre[0], centre[1], points[:, 2].max() + MARK["above"]))
    points = np.vstack([points, np.array(mark_at)[None] + [[0, 0, MARK["size"]], [0, 0, -MARK["size"]]]])
    return reps, hand, objs, poses, points, mark_at


def key_clip(keys, k, rep, hand, obj, far, near, mark_at, cam, font, turn, end):
    """Clip k's beats, from LEAD, everything held to `end`."""
    at = lambda beat, i=0: LEAD + TURN[beat][i] * turn  # noqa: E731
    r0, r1 = at("reach"), at("reach", 1)
    keys.visible(obj, (at("fade_in"), end))
    keys.prop(obj, "shown", (0.0, 0.0), (at("fade_in"), 0.0), (at("fade_in", 1), 1.0))
    keys.prop(obj, "tint", (0.0, 0.0), (r0, 0.0), (r1, 1.0))
    keys.prop(obj, "solid", (0.0, 0.0), (r0, 0.0), (r1, 1.0 if near else 0.0))
    keys.pose(obj, 0.0, *far)
    keys.pose(obj, r0, *far)
    if near:
        keys.pose(obj, r1, *near)
        keys.shape(hand, f"rep{k}", (0.0, 0.0), (r0, 0.0), (r1, 1.0))
    keys.pop(add_mark(rep["oor_mark"], INK, font, mark_at, cam), at("far"), at("near"))
    keys.pop(add_mark(rep["ir_mark"] or rep["oor_mark"], VERDICT_HEX[rep["verdict"]], font, mark_at, cam),
             at("near"), end + 1.0)  # past the last frame, so it never fades


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--swap", type=int, default=0, help="which of the scene's swap sessions")
    p.add_argument("--clip", type=int, required=True, help="0 for the session's own object, then the replacements")
    p.add_argument("--turn", type=float, default=5.0, help="seconds of a clip's beats")
    p.add_argument("--aspect", type=float, default=1.0, help="frame width over height")
    p.add_argument("--orbit", nargs=2, type=float, default=(100.0, 125.0),
                   help="degrees the camera eases round the cell over a clip, from the scene's azimuth")
    p.add_argument("--samples", type=int, default=32)
    args = script_args(video_args(p, width=720))
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    spec = json.loads((args.scenes / "scene.json").read_text(encoding="utf-8"))
    swap = spec["swaps"][args.swap]

    scene = reset_scene(args.samples)
    scene.cycles.transparent_max_bounces = 64  # ghosts seen through ghosts
    page_world(scene)
    cam = new_camera(scene, FOV)
    reps, hand, objs, poses, points, mark_at = build(args, spec, swap)
    if not 0 <= args.clip < len(reps):
        sys.exit(f"--clip must be 0-{len(reps) - 1}: {', '.join(r['object'] for r in reps)}")

    keys = Keys(args.fps)
    for i, obj in enumerate(objs):
        if i != args.clip:
            obj.hide_render = True
    rep, obj, (far, near) = reps[args.clip], objs[args.clip], poses[args.clip]
    font = bpy.data.fonts.load(spec["mark_font"])
    end = LEAD + args.turn + HOLD
    key_clip(keys, args.clip, rep, hand, obj, far, near, mark_at, cam, font, args.turn, end)

    azimuth = spec["camera"]["azimuth"]
    n = keys.frame(end)
    distance = drift(cam, points, azimuth, args.orbit, ELEVATION, FOV, args.aspect, MARGIN, n)
    add_lights(azimuth + float(np.mean(args.orbit)))
    scene.render.resolution_x, scene.render.resolution_y = args.width, round(args.width / args.aspect)
    scene.frame_start, scene.frame_end = 1, n
    print(f"CLIP {args.clip}: {rep['object']} ({rep['verdict']}), {end:.1f}s; camera {distance:.2f} m away",
          flush=True)
    write_output(scene, args.out.with_name(f"{args.out.stem}_{args.clip}_{rep['object']}{args.out.suffix}"),
                 args.fps, args.stills)


if __name__ == "__main__":
    main()
