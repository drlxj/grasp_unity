"""
The overview video (Demo 2): preview_camera_path's camera over a stage from
make_grasp_stage.py --pose anim, with every grasp in the dataset going from out of reach
to in reach.

Runs inside Blender, on that stage's .blend:
  blender -b <stage_all_anim_low_o35/stage.blend> --python overview_video.py --
          --scenes <scenes_all> --out <video.mp4> [--engine eevee|cycles] [--samples 16]
          [--width 960] [--fps 24] [--stills 0 9 19 32]

The stage opens out of reach: every hand in its out-of-reach gesture, every object a
ghost. A wave then sweeps across the columns, and as it passes each cell plays
bl_hand.OOR_TO_IR -- the hand moves into its grasp, the object turns solid, the joints
take their offset tint. No cell is treated differently from another: the wave's speed
is set so it reaches each close-up cell WAVE_LEAD seconds after the camera has arrived
there, so the camera happens to be looking when that cell's turn comes.

EEVEE by default, for previews: Workbench shows neither the ghosts nor the tints. EEVEE
has no shadow catcher, so the floor is hidden there and the cells float on the page, as
in the Workbench preview; the final render is Cycles, with the floor's shadows.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bl_common import page_world, script_args, use_gpu, video_args, write_output  # noqa: E402
from bl_hand import OOR_TO_IR, key_oor_to_ir  # noqa: E402
from preview_camera_path import ASPECT, Stage, closeup_times, key_camera  # noqa: E402

WAVE_LEAD = 1.0  # seconds a close-up cell stays out of reach once the camera is there


def cell_parts(empty):
    """A cell's (object, [joints, bones], residual), from the roles render_grasps gave them."""
    children = list(empty.children)
    obj = next(o for o in children if o.get("role") == "object")
    hand = sorted((o for o in children if o.get("role") == "hand"), key=lambda o: "lit" not in o)
    residual = [o for o in children if o.get("role") == "residual"]
    return obj, hand, residual


def key_wave(stage, spec, fps):
    """
    Key every cell's change at the moment the wave reaches its column: a straight front
    moving along the stage's u axis at the speed that takes it from the first close-up's
    column to the second's in the time the camera takes between them.
    """
    (a, b), (t_a, t_b) = ((c["object"], c["row"]) for c in spec["closeups"]), closeup_times()
    u = {key: float((pos - stage.origin) @ stage.u) for key, pos in stage.cells.items()}
    speed = (u[b] - u[a]) / (t_b - t_a)
    start = {key: t_a + WAVE_LEAD + (u[key] - u[a]) / speed for key in u}

    def frame(t):
        return round(t * fps) + 1

    for (object_name, row), t in start.items():
        key_oor_to_ir(frame, t, *cell_parts(bpy.data.objects[f"{object_name}_{row}"]))
    last = max(start.values()) + max(end for _, end in OOR_TO_IR.values())
    print(f"WAVE {speed:.2f} m/s along the stage: first cell at {min(start.values()):.1f}s, "
          f"last done at {last:.1f}s", flush=True)


def setup_look(scene, engine, samples):
    page_world(scene)
    if engine == "eevee":
        scene.render.engine = "BLENDER_EEVEE"
        scene.eevee.taa_render_samples = samples
        bpy.data.objects["Floor"].hide_render = True
        # EEVEE's default, dithered transparency leaves the ghosts grainy at preview
        # samples; blended is smooth, and drawing only each ghost's nearest surface keeps
        # its far side from showing through.
        for name in ("ObjectGhost", "Residual"):
            mat = bpy.data.materials[name]
            mat.surface_render_method = "BLENDED"
            mat.use_transparency_overlap = False
    else:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = samples
        print(f"CYCLES on {use_gpu(scene) or 'CPU'}", flush=True)
    scene.view_settings.view_transform = "Standard"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--engine", choices=("eevee", "cycles"), default="eevee")
    p.add_argument("--samples", type=int, default=16)
    args = script_args(video_args(p, width=960))
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()

    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = args.width, round(args.width / ASPECT)
    scene.render.resolution_percentage = 100
    spec = json.loads((args.scenes / "scene.json").read_text(encoding="utf-8"))
    stage = Stage(spec)
    print(f"STAGE {stage.width:.1f} m across, {stage.depth:.1f} m deep, {len(stage.cells)} cells", flush=True)
    setup_look(scene, args.engine, args.samples)
    key_camera(scene, stage, spec, args.fps)
    key_wave(stage, spec, args.fps)
    write_output(scene, args.out, args.fps, args.stills, "{stem}_t{t:05.1f}.png")


if __name__ == "__main__":
    main()
