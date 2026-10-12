"""
A rough fly-through of a saved grasp stage: the camera path of the overview video over
a still stage, rendered with the viewport's Workbench engine, to judge the camera's
moves and the stage's sense of scale before any animation is built.

Runs inside Blender, on a stage.blend from make_grasp_stage.py --save-blend:
  blender -b <stage.blend> --python preview_camera_path.py -- --scenes <scenes_all>
          --out <preview.mp4> [--width 960] [--fps 24] [--stills 0 8 13 27 40]

The path is a list of key poses (KEYS), each a time, a point looked at and where the
camera stands from it -- orbit and elevation as in render_grasps, a distance and a
vertical field of view. Between keys every quantity follows a monotone cubic, so the
camera eases through each key without overshooting, and stands still where two keys
repeat a pose. Distance is interpolated in log space: a push from 100 m to 1 m moves
as steadily as one from 10 m to 1 m.

Stage positions are given as (u, v): u along the rank of columns (0 at the first
column, metres), v back through the rows (0 at row 1, the near one). A column is also
named by its object, a cell by (object, row).

The cells the path stops at are the scene's highlights (core.picks.CLOSEUPS
and SWAPS): two close-ups of a grasp going from out of reach to in reach, then one
session's cell where its object is replaced, in turn, by the objects its frozen posture
was tried against -- shown out of reach (a pale ghost where the object stood, and the
judgement made at a distance), then, if it was brought in, solid where it was held, in
its outcome's colour with the in-reach judgement. This preview only swaps what is
shown; the hand and the out-of-reach states are the animation's job.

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
import render_grasps as rg  # noqa: E402  (only its helpers; its main() is not run)
from org_style import BONE_HEX, INK, JOINT_HEX, OBJECT_HEX, SURFACE, VERDICT_HEX  # noqa: E402

TARGET_Z = 0.08          # height looked at over a cell: about the middle of a grasp
SWAP_SECONDS = (25.4, 35.0)  # the replacements share this span, one after another
SWAP_REACH = 0.45            # share of each one's turn spent out of reach before it comes in
GHOST_SHARE = 0.6            # a refused ghost's colour: this much of its own, the rest the page's
MARK = dict(size=0.05, height=0.24)  # the judgement's glyph, in metres, above the cell's floor


def keys(stage, spec):
    """The key poses: (seconds, target, orbit, elevation, distance, fov)."""
    w = stage.width
    (a, b), swap = (stage.cell(c["object"], c["row"]) for c in spec["closeups"]), spec["swaps"][0]
    swapped = stage.cell(swap["object"], swap["row"])
    return [
        # 0-5 over the grid's left end, the rest running off to the right; pushing in
        (0.0, stage.at(1.4, 4.0), 20, 32, 7.0, 40),
        (5.0, stage.at(1.5, 6.0), 15, 28, 2.5, 40),
        # 5-19.5 in over the cells, two close-ups of four seconds, looked at from just in
        # front so the row before stays behind the camera
        (7.5, a, 10, 28, 0.60, 40),    # typical offset, shape plain: the mug
        (11.5, a, 18, 26, 0.55, 40),
        (13.5, stage.at(4.8, 8.0), 15, 25, 2.5, 40),
        (15.5, b, 10, 30, 0.60, 40),   # large offset, size unclear: the lid
        (19.5, b, 18, 28, 0.55, 40),
        # 19.5-25 up and back over the whole grid, every cell now in reach, down to the
        # replacement session's cell on the grid's left edge, seen from outside it
        (22.5, stage.at(w * 0.45, 12.0), -20, 35, 9.0, 40),
        (25.0, swapped, -65, 25, 0.80, 40),
        # 25-35 the replacements, one after another
        (35.0, swapped, -75, 25, 0.75, 40),
        # 35-40 lifting a little to look back over the grid, and hold
        (38.5, stage.at(1.5, 20.0), -55, 30, 5.0, 40),
        (40.0, stage.at(1.5, 20.0), -55, 30, 5.0, 40),
    ]


class Stage:
    """The laid-out grid, read back from the cell empties render_grasps left in the scene."""

    def __init__(self, spec, aspect):
        self.azimuth = spec["camera"]["azimuth"]
        self.aspect = aspect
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
    surface = rg.hex_to_linear(SURFACE)
    scene.world.color = surface[:3]
    for name, hex_color in (("Object", OBJECT_HEX), ("Bone", BONE_HEX), ("Joint", JOINT_HEX)):
        if name in bpy.data.materials:
            bpy.data.materials[name].diffuse_color = rg.hex_to_linear(hex_color)
    # Workbench's studio light greys a level floor; the stills have none, only its
    # shadows, so here the cells float on the page as they do there.
    bpy.data.objects["Floor"].hide_render = True
    scene.view_settings.view_transform = "Standard"


def flat(name, hex_color, share=1.0):
    """A Workbench colour: `share` of hex_color over the page."""
    page, ink = np.array(rg.hex_to_linear(SURFACE)), np.array(rg.hex_to_linear(hex_color))
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = tuple(page + (ink - page) * share)
    return mat


def shown(obj, spans, fps):
    """Key obj to render only within the (start, end) second spans."""
    def key(t, hidden):
        obj.hide_render = obj.hide_viewport = hidden
        for path in ("hide_render", "hide_viewport"):
            obj.keyframe_insert(path, frame=round(t * fps) + 1)
    key(0.0, True)
    for start, end in spans:
        key(start, False)
        key(end, True)


def add_mark(text, hex_color, empty, font, camera):
    curve = bpy.data.curves.new("Mark", "FONT")
    curve.body, curve.font, curve.size = text, font, MARK["size"]
    curve.align_x, curve.align_y = "CENTER", "CENTER"
    mark = bpy.data.objects.new("Mark", curve)
    bpy.context.scene.collection.objects.link(mark)
    mark.data.materials.append(flat("Mark", hex_color))
    mark.location = empty.location + Vector((0, 0, MARK["height"]))
    face = mark.constraints.new("TRACK_TO")  # turned to the camera wherever it goes
    face.target, face.track_axis, face.up_axis = camera, "TRACK_Z", "UP_Y"
    return mark


def add_swaps(spec, scenes, camera, fps):
    """
    The replacement session's cell takes each replacement object in turn: a pale ghost
    where its own object stood with the judgement made at a distance, then -- if it was
    brought in -- solid where it was held, in the outcome's colour, with the in-reach
    judgement; one turned down at a distance takes the colour as a ghost instead.
    """
    swap = spec["swaps"][0]
    column = next(c for c in spec["columns"] if c["object"] == swap["object"])
    cell = next(c for c in column["cells"] if c["row"] == swap["row"])
    empty = bpy.data.objects[f"{swap['object']}_{swap['row']}"]
    own = next(c for c in empty.children if c.data and c.data.name == swap["object"])
    lift = own.location.z - (rg.Y_UP_TO_Z_UP @ Vector(cell["obj_trans"])).z
    font = bpy.data.fonts.load(spec["mark_font"])
    start, end = SWAP_SECONDS
    turn = (end - start) / len(swap["replacements"])
    shown(own, [(0.0, start), (end, 1e3)], fps)

    def place(rep, rot, trans, mat):
        obj = rg.add_object(scenes / f"{rep['object']}.npz", rot, trans, mat)
        # add_object gives the material to the mesh, shared by every copy of the object,
        # so each copy here carries its own instead.
        obj.material_slots[0].link = "OBJECT"
        obj.material_slots[0].material = mat
        obj.parent = empty
        obj.location.z += lift
        return obj

    for k, rep in enumerate(swap["replacements"]):
        a = start + k * turn
        mid, b = a + turn * SWAP_REACH, a + turn
        ghost = place(rep, rep["obj_rot_oor"], rep["obj_trans_oor"], flat("Ghost", OBJECT_HEX, 0.5))
        shown(ghost, [(a, mid)], fps)
        shown(add_mark(rep["oor_mark"], INK, empty, font, camera), [(a + 0.3, mid)], fps)
        color = VERDICT_HEX[rep["verdict"]]
        if "obj_rot" in rep:
            solid = place(rep, rep["obj_rot"], rep["obj_trans"], flat("Reached", color))
            final = rep["ir_mark"]
        else:
            solid = place(rep, rep["obj_rot_oor"], rep["obj_trans_oor"], flat("Refused", color, GHOST_SHARE))
            final = rep["oor_mark"]
        shown(solid, [(mid, b)], fps)
        shown(add_mark(final, color, empty, font, camera), [(mid, b)], fps)


def set_video_output(scene, path, fps):
    scene.render.fps = fps
    settings = scene.render.image_settings
    if hasattr(settings, "media_type"):  # Blender 5: video is a media type of its own
        settings.media_type = "VIDEO"
    settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.filepath = str(path)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--stills", nargs="+", type=float, help="render only these seconds, as PNGs")
    args = p.parse_args(argv)
    # Blender resolves relative output paths against neither the shell's directory nor
    # this script's (render_grasps.main), so make them absolute here.
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()

    scene = bpy.context.scene
    aspect = 16 / 9
    scene.render.resolution_x, scene.render.resolution_y = args.width, round(args.width / aspect)
    scene.render.resolution_percentage = 100
    spec = json.loads((args.scenes / "scene.json").read_text(encoding="utf-8"))
    stage = Stage(spec, aspect)
    print(f"STAGE {stage.width:.1f} m across, {stage.depth:.1f} m deep, {len(stage.cells)} cells", flush=True)
    setup_look(scene)
    camera = scene.camera
    add_swaps(spec, args.scenes, camera, args.fps)

    # The whole path is keyed even for --stills, so a still at t is the video's frame there.
    key_list = keys(stage, spec)
    duration = key_list[-1][0]
    camera.data.sensor_fit = "VERTICAL"
    camera.data.clip_start = 0.01
    camera.data.clip_end = 2000.0
    times = np.arange(round(duration * args.fps) + 1) / args.fps
    for frame, (target, orbit, elevation, distance, fov) in enumerate(camera_poses(key_list, times), start=1):
        view = rg.direction(stage.azimuth + orbit, elevation)
        rg.look_at(camera, Vector(target) + view * distance, Vector(target))
        camera.data.angle_y = math.radians(fov)
        for path in ("location", "rotation_euler"):
            camera.keyframe_insert(path, frame=frame)
        camera.data.keyframe_insert("lens", frame=frame)
    scene.frame_start, scene.frame_end = 1, len(times)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.stills:
        for t in args.stills:
            scene.frame_set(round(t * args.fps) + 1)
            scene.render.filepath = str(args.out.with_name(f"{args.out.stem}_t{t:05.1f}.png"))
            bpy.ops.render.render(write_still=True)
            print(f"STILL t={t:g}s", flush=True)
    else:
        set_video_output(scene, args.out.resolve(), args.fps)
        bpy.ops.render.render(animation=True)
        print(f"RENDERED {len(times)} frames -> {args.out}", flush=True)
        # The stage with the path keyed on its camera, to scrub or adjust by hand.
        bpy.ops.wm.save_as_mainfile(filepath=str(args.out.with_suffix(".blend").resolve()), compress=True)


if __name__ == "__main__":
    main()
