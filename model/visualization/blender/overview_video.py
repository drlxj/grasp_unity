"""
The overview video (Demo 2): preview_camera_path's camera over a stage from
make_grasp_stage.py --pose flex, the whole dataset at once -- its size, nothing in it
singled out, nothing moving but the camera.

Runs inside Blender, on that stage's .blend:
  blender -b <stage_all_flex_low_o35/stage.blend> --python overview_video.py --
          --scenes <scenes_all> --out <video.mp4> [--engine eevee|cycles] [--samples 16]
          [--width 960] [--fps 24] [--stills 0 5 11 16]

Every cell is its in-reach grasp's palm with the out-of-reach gesture's bend of the
fingers (render_grasps --pose flex), the object solid.

EEVEE by default, for previews. EEVEE has no shadow catcher, so the floor is hidden
there and the cells float on the page, as in the Workbench preview; the final render is
Cycles, with the floor's shadows.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bl_common import page_world, script_args, use_gpu, video_args, write_output  # noqa: E402
from preview_camera_path import ASPECT, Stage, key_camera  # noqa: E402


def setup_look(scene, engine, samples):
    page_world(scene)
    if engine == "eevee":
        scene.render.engine = "BLENDER_EEVEE"
        scene.eevee.taa_render_samples = samples
        bpy.data.objects["Floor"].hide_render = True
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
    write_output(scene, args.out, args.fps, args.stills, "{stem}_t{t:05.1f}.png")


if __name__ == "__main__":
    main()
