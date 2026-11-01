"""
The overview figure's left half as it happens (Demo 1, to lay over the figure): its
mug and its one trial (core/export_hero.py) going from out of reach to in reach, seen
through the participant's eyes as the figure's panels are.

Runs inside Blender:
  blender -b --factory-startup --python closeup_oor_to_ir.py -- --scenes <scenes_hero>
          --out <file.mp4> [--width 1920] [--samples 64] [--stills 0.5 2 4.5]

The beats, in seconds (START, END and bl_hand.OOR_TO_IR):
  0   - 1     out of reach: the hand in its out-of-reach gesture, the mug a ghost where
              it stood once within reach
  1   - 3     the hand moves into its in-reach grasp, leaving a ghost of the gesture
              behind, and the mug turns solid
  3   - 4     the contact the grasp makes comes up on the mug's surface, coloured as in
              the figure (render_hero.paint_heat)
  4   - 6     hold

Both hands are where the figure draws them, each relative to the eye at its own frame.
One camera at the eye, upright, still, framing both hands, the mug and their shadows;
the figure's key light and occlusion. No floor but a shadow catcher under the lowest of them, so the
frames come out on the page colour with only the shadows on it.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bl_common import (add_floor, add_object, color_socket, fade_by, fading, hex_to_linear, key_prop, look_at,  # noqa: E402
                       material, new_camera, object_attr, page_world, script_args, video_args, world_verts,
                       write_output)
from bl_hand import (OBJECT_GHOST_ALPHA, OOR_TO_IR, RESIDUAL_ALPHA, ghost_skeleton,  # noqa: E402
                     key_oor_to_ir, keyed_skeleton, skeleton_points)
from org_style import BONE_HEX, CONTACT_RAMP, GHOST_HEX, JOINT_HEX, OBJECT_HEX  # noqa: E402
from render_hero import (LIGHTINGS, add_lights, cast_shadows, fresh_scene, from_eye, heat_material,  # noqa: E402
                         occluded, paint_heat)

START = 1.0     # seconds out of reach before the hand moves (bl_hand.OOR_TO_IR)
END = 6.0       # the rest is a hold
ASPECT = 16 / 9
FILL = 0.92     # of the frame the hands, the mug and their shadows span
DROP = 0.04     # m: the shadow catcher under the lowest hand or object


def contact_ghost():
    """The mug: its grey turning to the contact colours as "lit" rises, its opacity by "solid"."""
    mat = heat_material()
    tree = mat.node_tree
    base = tree.nodes["Principled BSDF"].inputs["Base Color"]
    mix = tree.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    color_socket(mix.inputs, "A").default_value = hex_to_linear(OBJECT_HEX)
    tree.links.new(base.links[0].from_socket, color_socket(mix.inputs, "B"))
    tree.links.new(object_attr(tree, "lit"), mix.inputs["Factor"])
    tree.links.new(color_socket(mix.outputs, None), base)
    return fade_by(occluded(mat, LIGHTINGS["key"]["ao"]), "solid", OBJECT_GHOST_ALPHA, 1.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--samples", type=int, default=64)
    args = script_args(video_args(p, width=1920))
    args.scenes, args.out = args.scenes.resolve(), args.out.resolve()
    spec = json.loads((args.scenes / "hero.json").read_text(encoding="utf-8"))
    oor, ir = spec["poses"]["oor"], spec["poses"]["ir"]

    scene = fresh_scene(args.samples)
    scene.cycles.transparent_max_bounces = 64  # ghosts seen through ghosts
    scene.cycles.denoising_input_passes = "RGB"  # a ghost's albedo is as grainy as its colour
    page_world(scene)
    obj = add_object(args.scenes / f"{ir['object']}.npz", ir["obj_rot"], ir["obj_trans"], contact_ghost())
    bpy.context.view_layer.update()
    d = paint_heat(obj, ir["hand"], CONTACT_RAMP)
    hand = keyed_skeleton(oor["hand"], {"IR": ir["hand"]}, spec, material("Joint", JOINT_HEX, 0.3),
                          material("Bone", BONE_HEX, 0.35), basis="OOR")
    residual = ghost_skeleton(oor["hand"], spec, fading("Residual", GHOST_HEX, 0.4, "fade", 0.0, RESIDUAL_ALPHA))

    fps = args.fps
    f = lambda t: round(t * fps) + 1  # noqa: E731
    key_oor_to_ir(f, START, obj, hand, residual)
    key_prop(obj, "lit", [(f(START + t), v) for t, v in zip(OOR_TO_IR["light"], (0.0, 1.0))])

    bpy.context.view_layer.update()
    points = np.vstack([world_verts(obj)] + [skeleton_points(h, spec["skeleton"]) for h in (oor["hand"], ir["hand"])])
    floor_z = float(points[:, 2].min()) - spec["joint_radius"] - DROP
    add_floor(floor_z, (0.0, 0.0))
    eye = np.zeros(3)
    target, fov = from_eye(np.vstack([points, cast_shadows(points, floor_z, LIGHTINGS["key"])]), eye, ASPECT, FILL)
    look_at(new_camera(scene, fov), Vector(eye), target)
    add_lights(LIGHTINGS["key"])

    scene.render.resolution_x, scene.render.resolution_y = args.width, round(args.width / ASPECT)
    scene.frame_start, scene.frame_end = 1, f(END)
    print(f"CLOSEUP {ir['object']}: nearest joint {d.min():.2f} cm off the surface; fov {fov:.1f}", flush=True)
    write_output(scene, args.out, fps, args.stills)


if __name__ == "__main__":
    main()
