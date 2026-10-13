"""
One cell going from out of reach to in reach, close up: the prototype of the overview
video's close-ups, rendered on its own.

Runs inside Blender:
  blender -b --factory-startup --python closeup_oor_to_ir.py -- --scenes <scenes_dir>
          --cell mug 2 --out <file.mp4> [--width 1280] [--samples 32] [--stills 0.5 2 4.5]

The beats, in seconds (START, END and bl_hand.OOR_TO_IR):
  0   - 1     out of reach: the hand in its out-of-reach gesture, the object a ghost
              where it stood once within reach
  1   - 3     the hand moves into its in-reach grasp, leaving a ghost of the gesture
              behind, and the object turns solid
  3   - 4     the in-reach joints light up by how far each moved: tinted on the offset
              ramp (absolute, as in the paper's figure), and glowing by their share of
              this hand's largest offset, so the joints that moved most stand out
  4   - 6     hold, the camera still drifting round

The two postures are the cell's `hand_oor` and `hand` from export_grasp_scenes.py, wrist
on wrist by translation only, as the paper measures them. The change itself is
bl_hand's OOR_TO_IR, the one the overview video's stage keys for every cell; this adds
the glow, which the stage leaves out.

Cycles, opaque: the camera sees the page colour and the floor's shadow catcher lays the
shadows on it, so the frames come out as the stills look after compose().
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bl_common import (FLOOR_DROP, add_floor, add_lights, add_object, drift, new_camera,  # noqa: E402
                       page_world, reset_scene, script_args, video_args, world_verts, write_output)
from bl_hand import key_oor_to_ir, oor_to_ir_cell, oor_to_ir_materials, skeleton_points  # noqa: E402

START = 1.0                # seconds out of reach before the hand moves (bl_hand.OOR_TO_IR)
END = 6.0                  # the rest is a hold, the camera still drifting round
GLOW_STRENGTH = 6.0        # emission at the joint that moved most
# Glow follows (offset / this hand's largest)^3: a joint that moved 70% as far as the
# furthest glows a third as bright, one at half an eighth. Relative, not on the ramp's
# absolute scale, which tops out at OFFSET_MAX_CM and would light every joint of a hand
# that moved a lot.
GLOW_POWER = 3.0
CAMERA = dict(orbit=(25.0, 50.0), elevation=22.0, fov=40.0, margin=1.15)


def find_cell(spec, object_name, row):
    for column in spec["columns"]:
        if column["object"] == object_name:
            for cell in column["cells"]:
                if cell["row"] == row:
                    return column, cell
    sys.exit(f"no cell {object_name} row {row} in this scene")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--cell", nargs=2, metavar=("OBJECT", "ROW"), required=True)
    p.add_argument("--samples", type=int, default=32)
    args = script_args(video_args(p, width=1280))
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    spec = json.loads((args.scenes / "scene.json").read_text(encoding="utf-8"))
    column, cell = find_cell(spec, args.cell[0], int(args.cell[1]))

    scene = reset_scene(args.samples)
    page_world(scene)
    mats = oor_to_ir_materials(GLOW_STRENGTH)
    obj = add_object(args.scenes / f"{column['object']}.npz", cell["obj_rot"], cell["obj_trans"], mats["obj"])
    hand, residual = oor_to_ir_cell(cell, spec, mats, glow_power=GLOW_POWER)
    lift = -world_verts(obj)[:, 2].min()
    for o in (obj, *hand, *residual):
        o.location.z += lift
    add_floor(-FLOOR_DROP, (0.0, 0.0))

    fps = args.fps
    f = lambda t: round(t * fps) + 1  # noqa: E731
    key_oor_to_ir(f, START, obj, hand, residual)

    # The camera drifts round the cell at one distance: the furthest any moment of the
    # drift needs to hold the object and both hands.
    bpy.context.view_layer.update()
    points = np.vstack([world_verts(o) for o in (obj, *hand, *residual)])
    points = np.vstack([points, skeleton_points(cell["hand"], spec["skeleton"]) + [0, 0, lift]])
    azimuth = spec["camera"]["azimuth"]
    aspect = 16 / 9
    n = f(END)
    cam = new_camera(scene, CAMERA["fov"])
    distance = drift(cam, points, azimuth, CAMERA["orbit"], CAMERA["elevation"], CAMERA["fov"], aspect,
                     CAMERA["margin"], n)
    add_lights(azimuth + float(np.mean(CAMERA["orbit"])))

    scene.render.resolution_x, scene.render.resolution_y = args.width, round(args.width / aspect)
    scene.frame_start, scene.frame_end = 1, n
    print(f"CELL {column['object']} row {cell['row']}: offsets mean "
          f"{np.mean(cell['offset_cm'][1:]):.2f} cm; camera {distance:.2f} m away", flush=True)
    write_output(scene, args.out, fps, args.stills)


if __name__ == "__main__":
    main()
