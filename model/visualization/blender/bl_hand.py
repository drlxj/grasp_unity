"""
The hand in Blender: 21 joints as spheres and 20 bones as cylinders, each kind one mesh
built by copying a template, so a stage of 1710 hands builds in seconds.

Two postures of one hand give meshes that match vertex for vertex, so a hand can carry
other postures as shape keys and move between them, each joint in a straight line
(bones stretch by at most a few millimetres on the way).

Runs inside Blender.
"""
import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from bl_common import (Y_UP_TO_Z_UP, color_socket, fading, hex_to_linear, key_prop, link_mesh, material,
                       object_attr, ramp_color)
from org_style import (BONE_HEX, GHOST_HEX, GHOST_SCALE, JOINT_HEX, OBJECT_HEX, OFFSET_MAX_CM,
                       OFFSET_RAMP)

_TEMPLATES = {}


def template(kind):
    """
    A unit sphere or a unit cylinder (radius 1, height 1 along z, centred), as vertices
    (n, 3), flat face indices and face sizes. Built once with bmesh and then copied with
    numpy: bmesh's own create ops slow down as the mesh they add to grows, and a stage
    needs ~70,000 of them.
    """
    if kind not in _TEMPLATES:
        bm = bmesh.new()
        if kind == "sphere":
            bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=10, radius=1.0)
        else:
            bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=1.0, radius2=1.0, depth=1.0)
        verts = np.array([v.co for v in bm.verts])
        faces = [[v.index for v in f.verts] for f in bm.faces]
        bm.free()
        _TEMPLATES[kind] = (verts, np.concatenate(faces), np.array([len(f) for f in faces]))
    return _TEMPLATES[kind]


def instanced_coords(kind, transforms):
    """The vertices of the template under each 4x4 transform, flat, as instanced_mesh lays them."""
    verts = template(kind)[0]
    transforms = np.asarray(transforms)
    return (np.einsum("kij,nj->kni", transforms[:, :3, :3], verts) + transforms[:, None, :3, 3]).ravel()


def instanced_mesh(name, kind, transforms):
    """One mesh holding a copy of the template under each 4x4 transform."""
    verts, loops, sizes = template(kind)
    n = len(transforms)
    loops = (loops[None] + len(verts) * np.arange(n)[:, None]).ravel()
    sizes = np.tile(sizes, n)

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(n * len(verts))
    mesh.vertices.foreach_set("co", instanced_coords(kind, transforms))
    mesh.loops.add(len(loops))
    mesh.loops.foreach_set("vertex_index", loops.astype(np.int32))
    mesh.polygons.add(len(sizes))
    mesh.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
    mesh.update(calc_edges=True)
    return mesh


def skeleton_transforms(hand, skeleton, joint_radius, bone_radius):
    """
    The 4x4 transforms placing the unit sphere at each joint and the unit cylinder along
    each bone, in Blender's axes.
    """
    points = [Y_UP_TO_Z_UP @ Vector(p) for p in hand]
    spheres = [np.array(Matrix.Translation(p) @ Matrix.Scale(joint_radius, 4)) for p in points]
    cylinders = []
    for a, b in skeleton:
        pa, pb = points[a], points[b]
        axis = pb - pa
        scale = Matrix.Diagonal((bone_radius, bone_radius, axis.length, 1.0))
        orient = axis.to_track_quat("Z", "Y").to_matrix().to_4x4()
        cylinders.append(np.array(Matrix.Translation((pa + pb) / 2) @ orient @ scale))
    return spheres, cylinders


PALM = [0, 5, 9, 13, 17]  # the wrist and the four fingers' knuckles: the hand's rigid part


def palm_aligned(hand, onto):
    """
    `hand` (21, 3) turned and moved, as one rigid body, so its palm (PALM) best fits
    `onto`'s (Kabsch): its fingers keep their own bend, set on the other hand's palm.
    """
    hand, onto = np.asarray(hand, float), np.asarray(onto, float)
    p, q = hand[PALM], onto[PALM]
    pc, qc = p.mean(axis=0), q.mean(axis=0)
    u, _, vt = np.linalg.svd((p - pc).T @ (q - qc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return (hand - pc) @ rot.T + qc


def skeleton_points(hand, skeleton, per_bone=4):
    """Points along a hand's bones, joints included, in Blender's axes: (N, 3)."""
    p = np.array(hand) @ np.array(Y_UP_TO_Z_UP).T
    s = np.linspace(0.0, 1.0, per_bone + 1)[:, None, None]
    a, b = (list(ends) for ends in zip(*skeleton))
    return (p[a] + s * (p[b] - p[a])).reshape(-1, 3)


def paint_joints(mesh, tint=None, glow=None):
    """
    Per-joint values onto a joints mesh, every vertex of a sphere taking its joint's:
    `tint`, (21, 4) linear RGBA, as the colour attribute 'tint'; `glow`, (21,), as the
    float attribute 'glow'.
    """
    n = len(template("sphere")[0])
    if tint is not None:
        mesh.color_attributes.new("tint", "FLOAT_COLOR", "POINT").data.foreach_set(
            "color", np.repeat(np.asarray(tint, np.float32), n, axis=0).ravel())
    if glow is not None:
        mesh.attributes.new("glow", "FLOAT", "POINT").data.foreach_set(
            "value", np.repeat(np.asarray(glow, np.float32), n))


def add_skeleton(hand, skeleton, joint_radius, bone_radius, joint_mat, bone_mat, joint_colors=None):
    """
    Spheres at the joints and cylinders along the bones, one mesh each. With
    joint_colors, (21, 4) linear RGBA, each sphere is painted its joint's colour, for a
    material that reads the 'tint' attribute.
    """
    spheres, cylinders = skeleton_transforms(hand, skeleton, joint_radius, bone_radius)
    joints = instanced_mesh("Joints", "sphere", spheres)
    paint_joints(joints, tint=joint_colors)
    return [link_mesh("Joints", joints, joint_mat),
            link_mesh("Bones", instanced_mesh("Bones", "cylinder", cylinders), bone_mat)]


def ghost_skeleton(hand, spec, mat):
    """A hand drawn as the out-of-reach ghost: thinner by GHOST_SCALE, all in one material."""
    return add_skeleton(hand, spec["skeleton"], spec["joint_radius"] * GHOST_SCALE,
                        spec["bone_radius"] * GHOST_SCALE, mat, mat)


def keyed_skeleton(base, postures, spec, joint_mat, bone_mat, *, basis="Basis", tint=None, glow=None):
    """
    The hand as [joints, bones] in the `base` posture, carrying each of `postures`
    ({key name: hand}) as a shape key, the basis named `basis`. tint and glow are painted
    onto the joints as paint_joints does.
    """
    sk, jr, br = spec["skeleton"], spec["joint_radius"], spec["bone_radius"]
    base_t = skeleton_transforms(base, sk, jr, br)
    targets = {name: skeleton_transforms(hand, sk, jr, br) for name, hand in postures.items()}
    objs = []
    for k, (kind, name, mat) in enumerate((("sphere", "Joints", joint_mat), ("cylinder", "Bones", bone_mat))):
        mesh = instanced_mesh(name, kind, base_t[k])
        if kind == "sphere":
            paint_joints(mesh, tint, glow)
        obj = link_mesh(name, mesh, mat)
        obj.shape_key_add(name=basis)
        for key, transforms in targets.items():
            obj.shape_key_add(name=key).data.foreach_set("co", instanced_coords(kind, transforms[k]))
        objs.append(obj)
    return objs


def tint_material():
    """Base colour read from each vertex's 'tint' attribute."""
    mat = material("JointTint", JOINT_HEX, 0.3)
    nodes = mat.node_tree.nodes
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "tint"
    mat.node_tree.links.new(attr.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"])
    return mat


def lighting_joints(glow_strength=0.0):
    """
    Joints that light up: plain joint grey until the object's "lit" rises, then the
    'tint' attribute as base colour. With glow_strength, also as emission, at that
    strength times the vertex's 'glow' attribute.
    """
    mat = material("JointLit", JOINT_HEX, 0.3)
    tree = mat.node_tree
    bsdf = tree.nodes["Principled BSDF"]
    lit = object_attr(tree, "lit")
    tint = tree.nodes.new("ShaderNodeAttribute")
    tint.attribute_name = "tint"
    base = tree.nodes.new("ShaderNodeMix")
    base.data_type = "RGBA"
    color_socket(base.inputs, "A").default_value = hex_to_linear(JOINT_HEX)
    tree.links.new(lit, base.inputs["Factor"])
    tree.links.new(tint.outputs["Color"], color_socket(base.inputs, "B"))
    tree.links.new(color_socket(base.outputs, None), bsdf.inputs["Base Color"])
    if glow_strength:
        glow = tree.nodes.new("ShaderNodeAttribute")
        glow.attribute_name = "glow"
        tree.links.new(tint.outputs["Color"], bsdf.inputs["Emission Color"])
        strength = tree.nodes.new("ShaderNodeMath")
        strength.operation = "MULTIPLY"
        tree.links.new(lit, strength.inputs[0])
        tree.links.new(glow.outputs["Fac"], strength.inputs[1])
        scaled = tree.nodes.new("ShaderNodeMath")
        scaled.operation = "MULTIPLY"
        scaled.inputs[1].default_value = glow_strength
        tree.links.new(strength.outputs[0], scaled.inputs[0])
        tree.links.new(scaled.outputs[0], bsdf.inputs["Emission Strength"])
    return mat


# --------------------------------------------------------------------------- out of reach to in reach

# One hand going from its out-of-reach gesture to its in-reach grasp, in seconds from the
# moment it starts to move: the hand moves into the grasp, leaving a ghost of the gesture
# behind; the object, a ghost where it stood once within reach, turns solid; then the
# in-reach joints take their offset tint.
OOR_TO_IR = dict(move=(0.0, 2.0), solid=(0.5, 2.0), ghost_in=(0.0, 0.5), light=(2.0, 3.0))
OBJECT_GHOST_ALPHA = 0.18  # the object out of reach: there, but not yet to be touched
RESIDUAL_ALPHA = 0.55      # the out-of-reach gesture left behind


def oor_to_ir_materials(glow_strength=0.0):
    """The materials OOR_TO_IR keys, by role: object, joint, bone, residual."""
    return dict(obj=fading("ObjectGhost", OBJECT_HEX, 0.55, "solid", OBJECT_GHOST_ALPHA, 1.0),
                joint=lighting_joints(glow_strength), bone=material("Bone", BONE_HEX, 0.35),
                residual=fading("Residual", GHOST_HEX, 0.4, "fade", 0.0, RESIDUAL_ALPHA))


def oor_to_ir_cell(cell, spec, mats, glow_power=None):
    """
    A cell's hand ready to go from out of reach to in reach: [joints, bones] keyed from
    `hand_oor` to `hand` (shape key "IR"), the joints tinted on the offset ramp, and the
    out-of-reach residual left behind, [joints, bones]. With glow_power, the joints also
    carry a 'glow' of (offset / this hand's largest) ** glow_power.
    """
    offsets = cell["offset_cm"]
    tint = [ramp_color(OFFSET_RAMP, cm / OFFSET_MAX_CM) for cm in offsets]
    glow = None if glow_power is None else [(cm / max(offsets)) ** glow_power for cm in offsets]
    hand = keyed_skeleton(cell["hand_oor"], {"IR": cell["hand"]}, spec, mats["joint"], mats["bone"],
                          basis="OOR", tint=tint, glow=glow)
    return hand, ghost_skeleton(cell["hand_oor"], spec, mats["residual"])


def key_oor_to_ir(frame, start, obj, hand, residual):
    """
    Key one cell's OOR_TO_IR beginning at `start` seconds; frame(t) turns seconds into a
    frame. Before it every part stays as it was set up: out of reach.
    """
    (m0, m1), (s0, s1), (g0, g1), (l0, l1) = (
        tuple(start + t for t in OOR_TO_IR[beat]) for beat in ("move", "solid", "ghost_in", "light"))
    for o in hand:
        key = o.data.shape_keys.key_blocks["IR"]
        for t, v in ((m0, 0.0), (m1, 1.0)):
            key.value = v
            key.keyframe_insert("value", frame=frame(t))
    key_prop(obj, "solid", ((frame(s0), 0.0), (frame(s1), 1.0)))
    for o in residual:
        key_prop(o, "fade", ((frame(g0), 0.0), (frame(g1), 1.0)))
    key_prop(hand[0], "lit", ((frame(l0), 0.0), (frame(l1), 1.0)))
