"""
What every Blender script here shares: the change of axes, the scene (Cycles, lights,
the shadow-catching floor, the page behind it), the camera's aim and fit, placing an
object's mesh, materials that fade or tint by a custom property of their object, and
writing stills or a video.

Runs inside Blender. Importing it puts visualization/ on sys.path, for org_style.
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from org_style import SURFACE  # noqa: E402

# The dataset is y-up, Blender z-up: a quarter turn about x, (x, y, z) -> (x, -z, y).
# Every position that enters the scene goes through this, and nothing else changes axes.
Y_UP_TO_Z_UP = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))

FLOOR_DROP = 0.15  # the floor sits this far under the objects' common bottom
SAFE_AREA = 0.96   # share of the half-frame a fitted camera lets the points fill

# Sun lights, so every cell on the stage is lit the same. (azimuth offset from the
# camera, elevation, strength in W/m2, angular diameter in degrees, casts shadows). The
# key comes from the upper left of the picture, the usual reading direction for light,
# and high. Only the key and the world cast shadows: the rim light stands behind the
# stage, low, and would drag long shadows towards the viewer. The key's 2 W/m2 plus the
# world's pi * strength make a face turned to it bright, not white.
LIGHTS = {
    "key": dict(azimuth=-50.0, elevation=72.0, strength=2.0, angle=12.0, shadow=True),
    "fill": dict(azimuth=70.0, elevation=30.0, strength=0.5, angle=30.0, shadow=False),
    "rim": dict(azimuth=175.0, elevation=40.0, strength=0.8, angle=20.0, shadow=False),
}
WORLD_STRENGTH = 0.18


def script_args(parser):
    """Parse what follows Blender's own `--` on the command line."""
    return parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


def hex_to_linear(hex_color):
    """'#rrggbb' in sRGB to linear RGBA, which is what Blender's colour inputs take."""
    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (*(lin(int(hex_color[i:i + 2], 16) / 255) for i in (1, 3, 5)), 1.0)


def ramp_color(ramp, value):
    """
    Linear RGBA at `value` (0..1) along sRGB hex stops spread evenly, blended in sRGB as
    matplotlib's LinearSegmentedColormap.from_list blends them.
    """
    stops = np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in ramp])
    x = min(max(value, 0.0), 1.0) * (len(stops) - 1)
    k = min(int(x), len(stops) - 2)
    srgb = stops[k] + (stops[k + 1] - stops[k]) * (x - k)
    return hex_to_linear("#" + "".join(f"{round(c * 255):02x}" for c in srgb))


# --------------------------------------------------------------------------- camera

def direction(azimuth_deg, elevation_deg):
    """aitviewer_utils.camera_direction, in Blender's axes."""
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return Y_UP_TO_Z_UP @ Vector((math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)))


def look_at(obj, position, target=Vector((0, 0, 0))):
    obj.location = position
    obj.rotation_euler = (target - position).to_track_quat("-Z", "Y").to_euler()


def screen_axes(view):
    """Right and up on screen for a camera looking back along `view`, as numpy arrays."""
    right = Vector((0, 0, 1)).cross(view).normalized()
    return np.array(right), np.array(view.cross(right))


def fit_camera(points, view, fov_deg, aspect):
    """
    aitviewer_utils.fit_distance around the points' centre on screen: where along `view`
    a camera with this vertical field of view must stand to hold every point.
    """
    right, up = screen_axes(view)
    v = np.array(view)
    target = right * (points @ right).min() / 2 + right * (points @ right).max() / 2 \
        + up * (points @ up).min() / 2 + up * (points @ up).max() / 2 + v * (points @ v).mean()
    q = points - target
    tan_v = math.tan(math.radians(fov_deg) / 2) * SAFE_AREA
    tan_h = tan_v * aspect
    along = q @ v
    distance = max(float(np.max(along + np.abs(q @ up) / tan_v)), float(np.max(along + np.abs(q @ right) / tan_h)))
    return Vector(target), distance


def new_camera(scene, fov):
    """The scene's camera, with this vertical field of view."""
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.sensor_fit = "VERTICAL"
    cam.data.angle_y = math.radians(fov)
    cam.data.clip_start = 0.01
    return cam


def drift(cam, points, azimuth, orbit, elevation, fov, aspect, margin, n_frames):
    """
    Key the camera easing round `points` from orbit[0] to orbit[1] over n_frames, at one
    distance: the furthest any moment of the drift needs to hold them all, times margin.
    Returns that distance.
    """
    fits = [fit_camera(points, direction(azimuth + o, elevation), fov, aspect) for o in np.linspace(*orbit, 9)]
    target = Vector(np.mean([np.array(t) for t, _ in fits], axis=0))
    distance = max(d for _, d in fits) * margin
    for frame in range(1, n_frames + 1):
        s = (frame - 1) / (n_frames - 1)
        o = orbit[0] + (orbit[1] - orbit[0]) * (3 * s * s - 2 * s ** 3)
        look_at(cam, target + direction(azimuth + o, elevation) * distance, target)
        cam.keyframe_insert("location", frame=frame)
        cam.keyframe_insert("rotation_euler", frame=frame)
    return distance


# --------------------------------------------------------------------------- scene

def use_gpu(scene):
    """
    Render Cycles on the GPU, OptiX if there is one. The device lives in the user
    preferences, not the .blend, so a script opening a saved scene must call this too, or
    a background run falls back to the CPU. Returns the backend, or None for the CPU.
    """
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            if any(d.type == backend for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == backend
                scene.cycles.device = "GPU"
                return backend
        except TypeError:
            continue
    scene.cycles.device = "CPU"
    return None


def reset_scene(samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    use_gpu(scene)
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    # Standard, not AgX/Filmic: the paper colours should come back as the colours given.
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = WORLD_STRENGTH
    scene.world = world
    return scene


def page_world(scene):
    """The world lights as reset_scene's does, but the camera sees the page colour."""
    tree = scene.world.node_tree
    light = tree.nodes["Background"]
    page = tree.nodes.new("ShaderNodeBackground")
    page.inputs["Color"].default_value = hex_to_linear(SURFACE)
    path = tree.nodes.new("ShaderNodeLightPath")
    mix = tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    tree.links.new(light.outputs[0], mix.inputs[1])
    tree.links.new(page.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], tree.nodes["World Output"].inputs["Surface"])
    scene.render.film_transparent = False


def add_lights(camera_azimuth):
    """The three suns, each placed by its angle from the camera's azimuth."""
    for name, spec in LIGHTS.items():
        light = bpy.data.lights.new(name, "SUN")
        light.energy = spec["strength"]
        light.angle = math.radians(spec["angle"])
        light.use_shadow = spec["shadow"]
        obj = bpy.data.objects.new(name, light)
        bpy.context.scene.collection.objects.link(obj)
        look_at(obj, direction(camera_azimuth + spec["azimuth"], spec["elevation"]))


def add_floor(height, centre):
    """A shadow catcher: invisible itself, it leaves only the shadows in the alpha."""
    bpy.ops.mesh.primitive_plane_add(size=400.0, location=(centre[0], centre[1], height))
    floor = bpy.context.active_object
    floor.name = "Floor"
    floor.is_shadow_catcher = True
    return floor


# --------------------------------------------------------------------------- objects

def link_mesh(name, mesh_or_bm, mat, smooth=True):
    if isinstance(mesh_or_bm, bmesh.types.BMesh):
        mesh = bpy.data.meshes.new(name)
        mesh_or_bm.to_mesh(mesh)
        mesh_or_bm.free()
    else:
        mesh = mesh_or_bm
    mesh.materials.append(mat)
    if smooth:
        mesh.shade_smooth()  # not a Python loop over faces: a stage holds ~20M of them
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def world_verts(obj):
    """An object's vertices in world space, (N, 3)."""
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    m = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


_MESHES = {}


def add_object(npz_path, rot, trans, mat):
    """The object, placed. Every cell of one object shares one mesh (Cycles instances it)."""
    if npz_path.stem not in _MESHES:
        data = np.load(npz_path)
        mesh = bpy.data.meshes.new(npz_path.stem)
        mesh.from_pydata(data["verts"].tolist(), [], data["faces"].tolist())
        mesh.validate()
        mesh.shade_smooth()
        mesh.set_sharp_from_angle(angle=math.radians(35))
        mesh.materials.append(mat)
        _MESHES[npz_path.stem] = mesh
    obj = bpy.data.objects.new(npz_path.stem, _MESHES[npz_path.stem])
    bpy.context.scene.collection.objects.link(obj)
    placement = Matrix.Identity(4)
    for i in range(3):
        placement[i][3] = trans[i]
        for j in range(3):
            placement[i][j] = rot[i][j]
    obj.matrix_world = Y_UP_TO_Z_UP.to_4x4() @ placement
    return obj


# --------------------------------------------------------------------------- materials

def material(name, hex_color, roughness, specular=0.5):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = hex_to_linear(hex_color)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = specular
    return mat


def object_attr(tree, name):
    """A custom property of the object being shaded, as a shader value."""
    node = tree.nodes.new("ShaderNodeAttribute")
    node.attribute_type = "OBJECT"
    node.attribute_name = name
    return node.outputs["Fac"]


def color_socket(sockets, name):
    """The colour socket of a Mix node, which keeps one socket of each type per name."""
    return next(s for s in sockets if s.type == "RGBA" and (name is None or s.name == name))


def fading(name, hex_color, roughness, prop, low, high):
    """A material whose opacity runs from `low` to `high` as the object's `prop` goes 0 to 1."""
    return fade_by(material(name, hex_color, roughness), prop, low, high)


def fade_by(mat, prop, low, high):
    """The material given an opacity running from `low` to `high` as the object's `prop` goes 0 to 1."""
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


# --------------------------------------------------------------------------- keys and output

def key_prop(obj, prop, frames_values):
    """Key the object's custom property `prop` to each (frame, value)."""
    for frame, value in frames_values:
        obj[prop] = value
        obj.keyframe_insert(f'["{prop}"]', frame=frame)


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


def write_output(scene, out, fps, stills, stem_format="{stem}_t{t:04.1f}.png"):
    """
    With `stills` (seconds), render just those frames as PNGs beside `out`; otherwise
    the whole frame range as a video at `out`, and the scene beside it as a .blend.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    if stills:
        for t in stills:
            scene.frame_set(round(t * fps) + 1)
            scene.render.filepath = str(out.with_name(stem_format.format(stem=out.stem, t=t)))
            bpy.ops.render.render(write_still=True)
            print(f"STILL t={t:g}s", flush=True)
    else:
        set_video_output(scene, out, fps)
        bpy.ops.render.render(animation=True)
        print(f"RENDERED {scene.frame_end - scene.frame_start + 1} frames -> {out}", flush=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(out.with_suffix(".blend")), compress=True)


def video_args(parser, width):
    """The arguments every video script takes, after its own."""
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=width)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--stills", nargs="+", type=float, help="render only these seconds, as PNGs")
    return parser

