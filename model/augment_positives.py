#!/usr/bin/env python3
"""
Rotation augmentation of the positives, as in the paper's training data: every positive
(features_ir_1_oor_1_*) is kept and gets n_rotation - 1 rotated copies next to it, so the
positives triple with the default n_rotation = 3 while the negatives stay as they are.

The rotation is the one of preprocess_hog.py in grab_inference_0026 (deleted there in
3d000cc, see its git history): Z in [-60, 60] degrees, X and Y in [-10, 10], combined as
Rz @ Rx @ Ry, with n_rotation = 3 as in the package's configs. One rotation is applied to
the whole sample, so the hand and the object keep their relative pose and the label holds:
hand joints (and in-reach joints, joint rotations) about the wrist, the object point
cloud, orientation and translation about the object's origin. The object BPS is encoded
again from the rotated point cloud.

The original augmentation was unseeded, so its rotations cannot be recovered; --seed
makes this one repeatable.

The output is a full copy of the input dataset (originals hard-linked, so it costs only
the new files) plus, per positive, features_ir_1_oor_1_{object}_rot{k}.npz, k = 1..n-1.
The training code's glob features_ir_1_oor_1*.npz picks the copies up.

Run from model/ (the BPS basis is read from ./files):
    python augment_positives.py                       # ../dataset/preprocessed_dataset_full -> ../dataset/preprocessed_dataset_aug
    python augment_positives.py -i IN -o OUT --n-rotation 3 --seed 0
"""
import argparse
import math
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from dataset_utils import _get_rigid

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
    """preprocess_hog.generate_random_rotation: uniform angles, Rz @ Rx @ Ry."""
    angles = {"z": rng.uniform(-range_z, range_z), "x": rng.uniform(-range_x, range_x),
              "y": rng.uniform(-range_y, range_y)}
    R = axis_rotation("z", angles["z"]) @ axis_rotation("x", angles["x"]) @ axis_rotation("y", angles["y"])
    return R, angles


def rotate_sample(d, R, bps):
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

    pcl = torch.from_numpy(out["object_pointcloud"])
    out["object_bps"] = bps.encode(pcl, feature_type=["dists"])["dists"].squeeze().cpu().numpy().astype(np.float32)
    return out


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main(args):
    _, bps, _, _ = _get_rigid()
    rng = np.random.default_rng(args.seed)
    src_root, dst_root = args.input.resolve(), args.output.resolve()
    if dst_root.exists() and any(dst_root.iterdir()):
        raise SystemExit(f"{dst_root} is not empty; remove it or pick another -o")

    files = sorted(p for p in src_root.rglob("*.npz"))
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
        for k in range(1, args.n_rotation):
            R, angles = random_rotation(rng, args.range_z, args.range_x, args.range_y)
            out_path = dst.with_name(f"{src.stem}_rot{k}.npz")
            np.savez(out_path, **rotate_sample(d, R, bps))
            n_new += 1
            log_lines.append(f"{rel.with_name(out_path.name).as_posix()} z={angles['z']:.3f} x={angles['x']:.3f} y={angles['y']:.3f}")

    (dst_root / "augmentation_log.txt").write_text(
        f"source {src_root}\nn_rotation {args.n_rotation} seed {args.seed} "
        f"range z +-{args.range_z} x +-{args.range_x} y +-{args.range_y} (Rz @ Rx @ Ry)\n" + "\n".join(log_lines) + "\n"
    )
    print(f"{len(files)} files linked, {n_pos} positives, {n_new} rotated copies -> {n_pos + n_new} positives in {dst_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", type=Path, default=Path("../dataset/preprocessed_dataset_full"))
    parser.add_argument("-o", "--output", type=Path, default=Path("../dataset/preprocessed_dataset_aug"))
    parser.add_argument("--n-rotation", type=int, default=3, help="copies per positive, the original included")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--range-z", type=float, default=60.0, help="degrees, uniform in [-r, r]")
    parser.add_argument("--range-x", type=float, default=10.0)
    parser.add_argument("--range-y", type=float, default=10.0)
    main(parser.parse_args())
