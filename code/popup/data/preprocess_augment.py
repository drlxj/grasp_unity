"""
Rotation augmentation of the positives, as in the paper's training data: every positive
(features_ir_1_oor_1_*) is kept and gets n_rotation - 1 rotated copies next to it, so the
positives triple with the default n_rotation = 3 while the negatives stay as they are.

Moved from grasp_unity/model/augment_positives.py. The rotation is the one of the original
package's preprocess_hog.py (deleted here in 3d000cc, see the git history): Z in [-60, 60]
degrees, X and Y in [-10, 10], combined as Rz @ Rx @ Ry. One rotation is applied to the
whole sample, so the hand and the object keep their relative pose and the label holds:
hand joints (and in-reach joints, joint rotations) about the wrist, the object point
cloud, orientation and translation about the object's origin. The object BPS is encoded
again from the rotated point cloud.

The original augmentation was unseeded, so its rotations cannot be recovered; the seed
makes this one repeatable.

The output is a full copy of the input dataset (originals hard-linked, so it costs only
the new files) plus, per positive, features_ir_1_oor_1_{object}_rot{k}.npz, k = 1..n-1,
and augmentation_log.txt with the angles. The training code's glob
features_ir_1_oor_1*.npz picks the copies up.
"""
import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from popup.data.preprocess_paper import link_or_copy, require_empty
from popup.data.preprocess_unity import UnityObjects

POSITIVE = "features_ir_1_oor_1_"


def axis_rotation(axis, degrees):
    """3x3 rotation about one axis, right-handed: x' = R @ x."""
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        m = [[1, 0, 0], [0, c, -s], [0, s, c]]
    elif axis == "y":
        m = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    else:
        m = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    return np.array(m, dtype=np.float32)


def random_rotation(rng, range_z=60.0, range_x=10.0, range_y=10.0):
    """Uniform angles, Rz @ Rx @ Ry."""
    angles = {"z": rng.uniform(-range_z, range_z), "x": rng.uniform(-range_x, range_x),
              "y": rng.uniform(-range_y, range_y)}
    R = axis_rotation("z", angles["z"]) @ axis_rotation("x", angles["x"]) @ axis_rotation("y", angles["y"])
    return R, angles


def rotate_sample(d, R, objects):
    """The npz arrays of sample `d`, all rotated by R, with the BPS encoded again."""
    out = {k: d[k] for k in d.files}
    pts = lambda a: (a.astype(np.float32) @ R.T).astype(np.float32)  # rows are points

    out["subject_joints_pos_rel2wrist"] = pts(d["subject_joints_pos_rel2wrist"])
    if d["in_reach_subject_joints_pos_rel2wrist"].dtype != object:  # None for non-positives
        out["in_reach_subject_joints_pos_rel2wrist"] = pts(d["in_reach_subject_joints_pos_rel2wrist"])
    out["object_pointcloud"] = pts(d["object_pointcloud"])
    out["object_translation"] = pts(d["object_translation"].reshape(-1, 3))
    out["object_orientation"] = (R @ d["object_orientation"]).astype(np.float32)

    # 6D joint rotations: the first two columns of each joint's 3x3, stored row by row (3, 2)
    rot6 = d["subject_joints_rot"].reshape(-1, 3, 2)
    out["subject_joints_rot"] = np.einsum("ij,njk->nik", R, rot6).reshape(-1, 6).astype(np.float32)

    out["object_bps"] = objects.encode_bps(torch.from_numpy(out["object_pointcloud"])).numpy().astype(np.float32)
    return out


def preprocess_augment(src_root, dst_root, n_rotation=3, seed=0, range_z=60.0, range_x=10.0, range_y=10.0):
    src_root, dst_root = Path(src_root).resolve(), Path(dst_root).resolve()
    require_empty(dst_root)
    objects = UnityObjects()
    rng = np.random.default_rng(seed)

    files = sorted(src_root.rglob("*.npz"))
    n_pos = n_new = 0
    log_lines = []
    for src in tqdm(files, ncols=80):
        rel = src.relative_to(src_root)
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        link_or_copy(src, dst)

        # not_sure/ holds unlabelled samples; only labelled positives in a session folder
        if not src.name.startswith(POSITIVE) or rel.parts[0] == "not_sure":
            continue
        n_pos += 1
        d = np.load(src, allow_pickle=True)
        for k in range(1, n_rotation):
            R, angles = random_rotation(rng, range_z, range_x, range_y)
            out_path = dst.with_name(f"{src.stem}_rot{k}.npz")
            np.savez(out_path, **rotate_sample(d, R, objects))
            n_new += 1
            log_lines.append(f"{rel.with_name(out_path.name).as_posix()} z={angles['z']:.3f} x={angles['x']:.3f} y={angles['y']:.3f}")

    (dst_root / "augmentation_log.txt").write_text(
        f"source {src_root}\nn_rotation {n_rotation} seed {seed} "
        f"range z +-{range_z} x +-{range_x} y +-{range_y} (Rz @ Rx @ Ry)\n" + "\n".join(log_lines) + "\n"
    )
    print(f"{len(files)} files linked, {n_pos} positives, {n_new} rotated copies -> {n_pos + n_new} positives in {dst_root}")
