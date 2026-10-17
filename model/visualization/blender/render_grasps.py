"""
Render a grasp stage in Blender: a set of cells from export_grasp_scenes.py set out on
one floor and photographed together.

Runs inside Blender, not the grasping env:
  blender -b --factory-startup --python render_grasps.py -- --scenes <dir> --out <dir>
          [--width 4000] [--samples 128] [--fov 20]
          [--rows level|packed] [--frame-cols 0 11] [--frame-rows 0 10] [--save-blend]
          [--elevation 15] [--orbit 35] [--aspect 1.7778] [--first-row near|far]
          [--pose ir|oor|both|anim|flex]

Each cell is its object in the object's default orientation with one grasp around it,
so every column shows one object the same way round and the hands reaching it from
wherever they did. Columns run left to right across the picture, a wider gap between
clusters, and rows recede from the viewer, spaced by what each cell actually covers on
screen so nothing overlaps. Every object's bottom sits at one height, FLOOR_DROP above a
shadow-catching floor. The camera frames the whole stage, or with --frame-cols and
--frame-rows (0-based, end excluded) only those cells, the rest still in the scene.

Each cell holds its trial's in-reach grasp, or with --pose oor the out-of-reach gesture
made before it, wrist on the same wrist; --pose both draws the out-of-reach hand as a
thin ghost under the in-reach one, each in-reach joint tinted by how far it moved. Cells
are laid out to clear both postures, so all of them show every cell in the same place.

--pose flex keeps the in-reach grasp's palm but bends its fingers as out of reach:
the out-of-reach gesture fitted onto the grasp by the palm alone (bl_hand.palm_aligned),
so it sits round the object as the grasp does, the object solid -- the overview video's
stage.

--pose anim builds the stage for the earlier overview video: every cell set to go from out of
reach to in reach (bl_hand.OOR_TO_IR) -- the hand in its out-of-reach gesture with the
in-reach grasp as a shape key, the object a ghost, the residual gesture ready to fade
in -- for overview_video.py to key. Each part carries its role ("object", "hand",
"residual") as a custom property, so the cell empties' children can be told apart.

The look (colours, the ghost, the offset ramp) comes from org_style, which this imports
from visualization/ -- it needs nothing Blender lacks.

The grid is always square to the viewing azimuth the cells were chosen for, so every
object faces its row the same way. The camera's own elevation sets how far apart the
rows stand -- the lower it looks, the deeper the rows must be spaced to clear each
other on screen -- and --orbit swings it round the stage from there, to look across
the ranks at a slant.

Writes <out>/stage.png, transparent but for the shadows; <out>/labels.json, the pixel
position above each column where its title would go; and with --save-blend the scene
itself, <out>/stage.blend, to take further by hand (a camera move, say).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bl_common import (FLOOR_DROP, add_floor, add_lights, add_object, direction, fit_camera,  # noqa: E402
                       look_at, material, ramp_color, reset_scene, screen_axes, script_args,
                       world_verts)
from bl_hand import (add_skeleton, oor_to_ir_cell, oor_to_ir_materials, palm_aligned, skeleton_points,  # noqa: E402
                     tint_material)
from org_style import (BONE_HEX, GHOST_HEX, GHOST_SCALE, JOINT_HEX, OBJECT_HEX,  # noqa: E402
                       OFFSET_MAX_CM, OFFSET_RAMP)

# The stage. Gaps are on screen, in metres at the stage's depth, between the extents of
# neighbouring cells.
COLUMN_GAP = 0.03
ROW_GAP = 0.03
SKYLINE_BIN = 0.01  # strip width for comparing silhouettes, in metres on screen
CLUSTER_GAP = 0.12  # added between two columns from different clusters
LAYOUT_POINTS = 4000  # at most this many vertices of a cell are used to lay it out


# --------------------------------------------------------------------------- stage

def build_cell(name, spec, column, cell, scenes, mats, pose):
    """
    One cell at the origin, parented to an empty that places it on the stage. Its object
    is lifted so its bottom is at z = 0. Returns (empty, world vertices before placing),
    covering both postures where the cell has two.
    """
    obj = add_object(scenes / f"{column['object']}.npz", cell["obj_rot"], cell["obj_trans"], mats["obj"])
    shown = cell["hand_oor"] if pose in ("oor", "anim") else cell["hand"]
    if pose == "flex":
        shown = palm_aligned(cell["hand_oor"], cell["hand"])
    if pose == "anim":
        moving, residual = oor_to_ir_cell(cell, spec, mats)
        hand = moving + residual
        for part, role in ((obj, "object"), *((o, "hand") for o in moving), *((o, "residual") for o in residual)):
            part["role"] = role
        obj["solid"] = 0.0
        moving[0]["lit"] = 0.0
        for o in residual:
            o["fade"] = 0.0
    elif pose == "both":
        tints = [ramp_color(OFFSET_RAMP, cm / OFFSET_MAX_CM) for cm in cell["offset_cm"]]
        hand = add_skeleton(cell["hand_oor"], spec["skeleton"], spec["joint_radius"] * GHOST_SCALE,
                            spec["bone_radius"] * GHOST_SCALE, mats["ghost"], mats["ghost"])
        hand += add_skeleton(cell["hand"], spec["skeleton"], spec["joint_radius"], spec["bone_radius"],
                             mats["tint"], mats["bone"], joint_colors=tints)
    else:
        hand = add_skeleton(shown, spec["skeleton"], spec["joint_radius"], spec["bone_radius"],
                            mats["joint"], mats["bone"])
    lift = -world_verts(obj)[:, 2].min()
    points = np.vstack([world_verts(o) for o in (obj, *hand)])
    points = points[::max(1, len(points) // LAYOUT_POINTS)]
    if "hand_oor" in cell:  # the posture not drawn still takes its room
        other = cell["hand"] if pose in ("oor", "anim") else cell["hand_oor"]
        points = np.vstack([points, skeleton_points(other, spec["skeleton"])])
    points = points + [0, 0, lift]
    empty = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(empty)
    for child in (obj, *hand):
        child.parent = empty
        child.location.z += lift
    return empty, points


def skyline_step(a_along, a_across, b_along, b_across, gap):
    """
    How far along one screen axis b must sit past a so that the two silhouettes keep
    `gap` apart. Both are cut into strips SKYLINE_BIN wide across that axis; in each
    strip only a's furthest point and b's nearest one matter, and each strip of a is
    checked against b's strips within `gap` of it. So b may tuck into a notch a leaves,
    which a bounding box would never allow.
    """
    lo = min(a_across.min(), b_across.min())
    ia = ((a_across - lo) / SKYLINE_BIN).astype(int)
    ib = ((b_across - lo) / SKYLINE_BIN).astype(int)
    n = max(ia.max(), ib.max()) + 1
    a_far = np.full(n, -np.inf)
    np.maximum.at(a_far, ia, a_along)
    b_near = np.full(n, np.inf)
    np.minimum.at(b_near, ib, b_along)
    reach = math.ceil(gap / SKYLINE_BIN)
    step = -np.inf
    for k in range(-reach, reach + 1):
        shifted = np.full(n, np.inf)
        if k >= 0:
            shifted[:n - k] = b_near[k:]
        else:
            shifted[-k:] = b_near[:n + k]
        both = np.isfinite(a_far) & np.isfinite(shifted)
        if both.any():
            step = max(step, float((a_far[both] - shifted[both]).max()))
    return step + gap


def lay_out(grid, clusters, view, elevation_deg, level_rows, near_first):
    """
    Offsets that set the cells out on the floor, and each column's centre on screen.

    `grid[c][r]` holds the (N, 3) vertices of column c, row r; columns may differ in
    length. Rows first: down each column, each cell sits as close under the one before
    as their silhouettes allow (skyline_step). With level_rows, a row's step is the
    largest any column needs, so rows run straight across the stage; without, each
    column is packed on its own. Then columns, each as close to the last as the two
    columns' whole silhouettes allow, plus CLUSTER_GAP where the cluster changes.
    Row 1 stands furthest back, or with near_first, at the front.

    Rows step across the floor away from the viewer, and a step d that way moves a
    point d * sin(elevation) up the screen. Spacing is solved on an orthographic view
    of the stage; the gaps take up what perspective adds.
    """
    right, up = screen_axes(view)
    sx = [[pts @ right for pts in col] for col in grid]
    sy = [[pts @ up for pts in col] for col in grid]

    sign = 1.0 if near_first else -1.0  # each row further up the screen, or further down

    def row_step(c, r):
        return skyline_step(sign * sy[c][r - 1], sx[c][r - 1], sign * sy[c][r], sx[c][r], ROW_GAP)

    if level_rows:
        n_rows = max(len(col) for col in grid)
        steps = [max(row_step(c, r) for c in range(len(grid)) if len(grid[c]) > r) for r in range(1, n_rows)]
        ys = [[sign * sum(steps[:r]) for r in range(len(col))] for col in grid]
    else:
        ys = []
        for c, col in enumerate(grid):
            steps = [row_step(c, r) for r in range(1, len(col))]
            ys.append([sign * sum(steps[:r]) for r in range(len(col))])

    xs = [0.0]
    for c in range(1, len(grid)):
        a_x, a_y = np.concatenate(sx[c - 1]), np.concatenate([s + y for s, y in zip(sy[c - 1], ys[c - 1])])
        b_x, b_y = np.concatenate(sx[c]), np.concatenate([s + y for s, y in zip(sy[c], ys[c])])
        step = skyline_step(a_x, a_y, b_x, b_y, COLUMN_GAP)
        xs.append(xs[-1] + step + (CLUSTER_GAP if clusters[c] != clusters[c - 1] else 0.0))

    away = -np.array(view)  # from the camera towards the stage, flattened onto the floor
    away[2] = 0.0
    away /= np.linalg.norm(away)
    sin_el = math.sin(math.radians(elevation_deg))
    offsets = [[right * xs[c] + away * (y / sin_el) for y in ys[c]] for c in range(len(grid))]
    centres = [xs[c] + (min(s.min() for s in sx[c]) + max(s.max() for s in sx[c])) / 2 for c in range(len(grid))]
    top = max(s.max() for s in (col[0] for col in sy))
    return offsets, centres, top


# --------------------------------------------------------------------------- main

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, default=4000, help="render width in pixels")
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--fov", type=float, default=20.0,
                   help="vertical field of view in degrees; smaller flattens the perspective")
    p.add_argument("--rows", choices=("level", "packed"), default="level",
                   help="rows straight across the stage, or each column packed on its own")
    p.add_argument("--frame-cols", nargs=2, type=int, metavar=("START", "END"))
    p.add_argument("--frame-rows", nargs=2, type=int, metavar=("START", "END"))
    p.add_argument("--save-blend", action="store_true")
    p.add_argument("--elevation", type=float, help="camera elevation in degrees (default: the scene's)")
    p.add_argument("--orbit", type=float, default=0.0,
                   help="degrees the camera swings round the stage from the grid's own azimuth")
    p.add_argument("--aspect", type=float, help="frame width over height (default: fit the framed cells)")
    p.add_argument("--first-row", choices=("far", "near"), default="far")
    p.add_argument("--pose", choices=("ir", "oor", "both", "anim", "flex"), default="ir",
                   help="the in-reach grasp, the out-of-reach gesture, both, wrist on wrist, "
                        "or every cell ready to go from one to the other")
    return script_args(p)


def main():
    args = parse_args()
    # Blender resolves a relative output path against neither the shell's directory nor
    # this script's, so make both absolute here.
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    spec = json.loads((args.scenes / "scene.json").read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()

    def elapsed():
        return f"{time.perf_counter() - started:.0f}s"

    scene = reset_scene(args.samples)
    if args.pose == "anim":
        mats = oor_to_ir_materials()
        scene.cycles.transparent_max_bounces = 64  # rows of ghosts seen through one another
    else:
        mats = dict(obj=material("Object", OBJECT_HEX, 0.55, 0.3), bone=material("Bone", BONE_HEX, 0.35),
                    joint=material("Joint", JOINT_HEX, 0.3), tint=tint_material(),
                    ghost=material("Ghost", GHOST_HEX, 0.4))
    azimuth = spec["camera"]["azimuth"]
    elevation = spec["camera"]["elevation"] if args.elevation is None else args.elevation
    grid_view = direction(azimuth, elevation)  # the grid is laid out square to this
    view = direction(azimuth + args.orbit, elevation)  # from the stage towards the camera
    right, up = screen_axes(view)

    empties, grid = [], []
    for column in spec["columns"]:
        empties.append([])
        grid.append([])
        for cell in column["cells"]:
            empty, points = build_cell(f"{column['object']}_{cell['row']}", spec, column, cell,
                                       args.scenes, mats, args.pose)
            empties[-1].append(empty)
            grid[-1].append(points)
        print(f"BUILT {column['object']} ({elapsed()})", flush=True)

    clusters = [column.get("cluster", 0) for column in spec["columns"]]
    offsets, centres, top = lay_out(grid, clusters, grid_view, elevation, args.rows == "level",
                                    args.first_row == "near")
    for col_empties, col_offsets in zip(empties, offsets):
        for empty, offset in zip(col_empties, col_offsets):
            empty.location = Vector(offset)
    print(f"LAID OUT ({elapsed()})", flush=True)
    add_floor(-FLOOR_DROP, np.mean([o for col in offsets for o in col], axis=0))
    add_lights(azimuth + args.orbit)

    # Frame the chosen cells and, straight below them, the floor their shadows fall on.
    cols = range(*args.frame_cols) if args.frame_cols else range(len(grid))
    rows = range(*args.frame_rows) if args.frame_rows else range(max(len(col) for col in grid))
    placed = np.vstack([grid[c][r] + offsets[c][r] for c in cols for r in rows if r < len(grid[c])])
    shadows = placed.copy()
    shadows[:, 2] = -FLOOR_DROP
    framed = np.vstack([placed, shadows])
    aspect = args.aspect or np.ptp(framed @ right) / np.ptp(framed @ up)
    scene.render.resolution_x = args.width
    scene.render.resolution_y = round(args.width / aspect)
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.angle_y = math.radians(args.fov)
    cam_data.clip_start = 0.01
    cam_data.clip_end = 1000.0
    camera = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(camera)
    target, distance = fit_camera(framed, view, args.fov, aspect)
    look_at(camera, target + view * distance, target)
    scene.camera = camera
    bpy.context.view_layer.update()  # so the camera's matrix_world is current for projecting

    # Where each column's title goes: above its centre, at the top of the first row (which
    # lay_out leaves in place across the screen, unmoved up or down it).
    width, height = scene.render.resolution_x, scene.render.resolution_y
    labels = []
    grid_right, grid_up = screen_axes(grid_view)
    for column, centre in zip(spec["columns"], centres):
        anchor = Vector(grid_right * centre + grid_up * top)
        u, v, _ = world_to_camera_view(scene, camera, anchor)
        labels.append(dict(title=column["object"], x=u * width, y=(1 - v) * height))
    (args.out / "labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")

    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(args.out / "stage.blend"), compress=True)
    scene.render.filepath = str(args.out / "stage.png")
    bpy.ops.render.render(write_still=True)
    print(f"RENDERED stage.png {width}x{height} ({elapsed()})", flush=True)


if __name__ == "__main__":
    main()
