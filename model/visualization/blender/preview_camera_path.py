"""
A rough fly-through of a saved grasp stage: the camera path of the overview video over
a still stage, rendered with the viewport's Workbench engine, to judge the camera's
moves and the stage's sense of scale before any animation is built.

Runs inside Blender, on a stage.blend from make_grasp_stage.py --save-blend:
  blender -b <stage.blend> --python preview_camera_path.py -- --scenes <scenes_all>
          --out <preview.mp4> [--width 960] [--fps 24] [--stills 0 8 13 27 32]

The path is a list of key poses (keys()), each a time, a point looked at and where the
camera stands from it -- orbit and elevation as in render_grasps, a distance and a
vertical field of view. Between keys every quantity follows a monotone cubic, so the
camera eases through each key without overshooting, and stands still where two keys
repeat a pose. Distance is interpolated in log space: a push from 100 m to 1 m moves
as steadily as one from 10 m to 1 m.

Stage positions are given as (u, v): u along the rank of columns (0 at the first
column, metres), v back through the rows (0 at row 1, the near one). A column is also
named by its object, a cell by (object, row).

The path shows the dataset's size and nothing in it singled out: it starts low and
close over the grid's left end, a few grasps legible, and pulls back across the
rows as it rises and drifts right, and settles looking down on about a third of the
grid's columns -- near enough that every cell reads as a hand round an object, the
grid running on out of frame on every side.

With --stills, writes only those moments as PNGs next to --out, to check the framing.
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
from bl_common import direction, hex_to_linear, look_at, script_args, video_args, write_output  # noqa: E402
from org_style import BONE_HEX, JOINT_HEX, OBJECT_HEX, SURFACE  # noqa: E402

TARGET_Z = 0.08        # height looked at over a cell: about the middle of a grasp
ASPECT = 16 / 9


def keys(stage, spec):
    """The key poses: (seconds, target, orbit, elevation, distance, fov)."""
    w = stage.width
    end = stage.at(w * 0.3, 3.5)
    return [
        # low and close over the left end, a few grasps legible, the rest running off
        (0.0, stage.at(1.0, 1.5), 25, 18, 1.6, 40),
        (5.0, stage.at(2.2, 3.0), 18, 22, 2.8, 40),
        # rising and pulling back while drifting right
        (11.0, stage.at(w * 0.3, 5.5), 5, 34, 5.5, 40),
        # settling down on about a third of the grid's columns and its first rows, every
        # cell legible, the grid running on out of frame on every side
        (16.0, end, -8, 42, 4.6, 40),
        (19.0, end, -10, 44, 4.8, 40),
    ]


class Stage:
    """The laid-out grid, read back from the cell empties render_grasps left in the scene."""

    def __init__(self, spec):
        self.azimuth = spec["camera"]["azimuth"]
        self.columns = [c["object"] for c in spec["columns"]]
        objs = bpy.data.objects
        self.cells = {(c["object"], cell["row"]): np.array(objs[f"{c['object']}_{cell['row']}"].location)
                      for c in spec["columns"] for cell in c["cells"]}
        self.origin = self.cells[(self.columns[0], 1)]
        across = self.cells[(self.columns[-1], 1)] - self.origin
        n = max(r for _, r in self.cells)
        back = self.cells[(self.columns[0], n)] - self.origin
        self.width, self.depth = np.linalg.norm(across), np.linalg.norm(back)
        self.u, self.v = across / self.width, back / self.depth

    def at(self, u, v, z=TARGET_Z):
        return self.origin + u * self.u + v * self.v + np.array([0, 0, z])

    def cell(self, obj, row):
        return self.cells[(obj, row)] + np.array([0, 0, TARGET_Z])


def pchip(t, x, y):
    """Fritsch-Carlson monotone cubic through (t, y), evaluated at x; y is (k, d)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    h = np.diff(t)[:, None]
    delta = np.diff(y, axis=0) / h
    m = np.zeros_like(y)
    for k in range(1, len(t) - 1):
        a, b = delta[k - 1], delta[k]
        w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            harmonic = (w1 + w2) / (w1 / a + w2 / b)
        m[k] = np.where((a * b > 0), harmonic, 0.0)
    i = np.clip(np.searchsorted(t, x, side="right") - 1, 0, len(t) - 2)
    s = ((x - t[i]) / h[i, 0])[:, None]
    h00, h10 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s
    h01, h11 = -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    return h00 * y[i] + h10 * h[i] * m[i] + h01 * y[i + 1] + h11 * h[i] * m[i + 1]


def camera_poses(key_list, times):
    """(position, target, fov) per time, from the key poses."""
    t = [k[0] for k in key_list]
    y = [[*k[1], k[2], k[3], math.log(k[4]), k[5]] for k in key_list]
    for row in pchip(t, np.asarray(times, float), y):
        target, orbit, elevation, log_d, fov = row[:3], row[3], row[4], row[5], row[6]
        yield target, orbit, elevation, math.exp(log_d), fov


def key_camera(scene, stage, spec, fps):
    """Key the scene's camera along keys() and set the frame range to the path's length."""
    camera = scene.camera
    key_list = keys(stage, spec)
    print("KEYS " + "  ".join(f"{k[0]:g}s" for k in key_list), flush=True)
    camera.data.sensor_fit = "VERTICAL"
    camera.data.clip_start = 0.01
    camera.data.clip_end = 2000.0
    times = np.arange(round(key_list[-1][0] * fps) + 1) / fps
    for frame, (target, orbit, elevation, distance, fov) in enumerate(camera_poses(key_list, times), start=1):
        view = direction(stage.azimuth + orbit, elevation)
        look_at(camera, Vector(target) + view * distance, Vector(target))
        camera.data.angle_y = math.radians(fov)
        for path in ("location", "rotation_euler"):
            camera.keyframe_insert(path, frame=frame)
        camera.data.keyframe_insert("lens", frame=frame)
    scene.frame_start, scene.frame_end = 1, len(times)


def setup_look(scene):
    """Workbench, the paper's colours flat on an off-white page, soft shadows on the floor."""
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.film_transparent = False
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "MATERIAL"
    shading.show_shadows = True
    shading.shadow_intensity = 0.25
    shading.show_cavity = False
    scene.display.render_aa = "8"
    scene.display.light_direction = (-0.4, 0.3, 0.87)
    surface = hex_to_linear(SURFACE)
    scene.world.color = surface[:3]
    for name, hex_color in (("Object", OBJECT_HEX), ("Bone", BONE_HEX), ("Joint", JOINT_HEX)):
        if name in bpy.data.materials:
            bpy.data.materials[name].diffuse_color = hex_to_linear(hex_color)
    # Workbench's studio light greys a level floor; the stills have none, only its
    # shadows, so here the cells float on the page as they do there.
    bpy.data.objects["Floor"].hide_render = True
    scene.view_settings.view_transform = "Standard"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    args = script_args(video_args(p, width=960))
    # Blender resolves relative output paths against neither the shell's directory nor
    # this script's (render_grasps.main), so make them absolute here.
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()

    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = args.width, round(args.width / ASPECT)
    scene.render.resolution_percentage = 100
    spec = json.loads((args.scenes / "scene.json").read_text(encoding="utf-8"))
    stage = Stage(spec)
    print(f"STAGE {stage.width:.1f} m across, {stage.depth:.1f} m deep, {len(stage.cells)} cells", flush=True)
    setup_look(scene)

    # The whole path is keyed even for --stills, so a still at t is the video's frame there.
    key_camera(scene, stage, spec, args.fps)

    write_output(scene, args.out, args.fps, args.stills, "{stem}_t{t:05.1f}.png")


if __name__ == "__main__":
    main()
