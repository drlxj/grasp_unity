"""
Preprocess the raw ORG_dataset (Unity captures) into the paper's training dataset.

Input layout:
    <raw_root>/<user>/<object>/**/all_trials.json

Each all_trials.json holds 6 hand-object pairs per trial (the target object and the 5
candidate objects shown in its place). For every valid pair (ir != 2 and oor != 2):
  1. Convert Unity's left-handed coordinates into a right-handed frame, pose the object
     point cloud from assets/unity_objects.npz, and encode its 4096-D BPS descriptor.
  2. Transform every hand array into the object's local frame (O^T h, without subtracting
     object translation) and tag the file with hand_frame = "object".
  3. Write one npz per pair:
         <out_root>/<user>/<target>_<json_idx>/t_<trial_idx>/features_ir_<ir>_oor_<oor>_<object>.npz
  4. Duplicate every positive (ir == 1 and oor == 1) via hard links (falling back to copy)
     so each positive appears `copies` times (default 3: original + _dup1 + _dup2).
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch

ASSETS = Path(__file__).resolve().parents[2] / "assets" / "unity_objects.npz"

# Unity's left-handed frame to the right-handed one used here, by mirroring x.
# T_QUAT_UNITY2PYTHON applies the same mirror to (w, x, y, z) quaternions.
R_UNITY2PYTHON = torch.tensor([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
T_QUAT_UNITY2PYTHON = torch.eye(4)
T_QUAT_UNITY2PYTHON[1:, 1:] = -R_UNITY2PYTHON


class UnityObjects:
    """Object point clouds by name, (1024, 3) each, and the BPS encoder of the dataset."""

    def __init__(self, path=ASSETS):
        d = np.load(path)
        self.pcl = {str(n): torch.from_numpy(p) for n, p in zip(d["names"], d["pcl"])}
        self.bps_basis = torch.from_numpy(d["bps_basis"]).to(torch.float32)  # (4096, 3)

    def get_pcl(self, name):
        if name not in self.pcl:
            raise KeyError(
                f"Object '{name}' is not in {ASSETS.name}. Known objects: {', '.join(sorted(self.pcl))}"
            )
        return self.pcl[name]

    def encode_bps(self, pcl):
        """BPS 'dists' of one point cloud (P, 3): distance from each basis point to its nearest point, (4096,)."""
        pcl = pcl.to(torch.float32)
        d2 = ((self.bps_basis[:, None, :] - pcl[None, :, :]) ** 2).sum(-1)  # (4096, P)
        nearest = pcl[d2.argmin(dim=1)]
        return torch.sqrt(((nearest - self.bps_basis) ** 2).sum(-1))


def quaternion_to_matrix(quats):
    """(..., 4) quaternions in (w, x, y, z) order to (..., 3, 3) rotation matrices."""
    w, x, y, z = torch.unbind(quats, -1)
    two_s = 2.0 / (quats * quats).sum(-1)
    o = torch.stack(
        (
            1 - two_s * (y * y + z * z), two_s * (x * y - z * w), two_s * (x * z + y * w),
            two_s * (x * y + z * w), 1 - two_s * (x * x + z * z), two_s * (y * z - x * w),
            two_s * (x * z - y * w), two_s * (y * z + x * w), 1 - two_s * (x * x + y * y),
        ),
        -1,
    )
    return o.reshape(quats.shape[:-1] + (3, 3))


def unity_to_python(vec):
    """(N, 3) Unity vectors to the right-handed frame."""
    return torch.einsum("ij,nj->ni", R_UNITY2PYTHON, vec)


def unity_quat_to_matrix(quat_unity):
    """(N, 4) Unity quaternions (x, y, z, w) to (N, 3, 3) rotations in the right-handed frame."""
    quat = torch.einsum("ij,nj->ni", T_QUAT_UNITY2PYTHON, quat_unity[:, [3, 0, 1, 2]])
    return quaternion_to_matrix(quat)


def hand_pointcloud(joint_positions, root_position):
    """The 20 joints about the wrist, in the right-handed frame, with the wrist (0, 0, 0) prepended: (21, 3)."""
    hand = unity_to_python(torch.Tensor(joint_positions - root_position))
    return torch.cat([torch.zeros((1, 3)), hand], dim=0)


def rotation_matrix_to_6d(R):
    return R[..., :3, :2].reshape(*R.shape[:-2], 6)


def to_object_frame(arrays):
    """Rotate every hand array in `arrays` into the object's local frame (p -> O^T p)."""
    out = dict(arrays)
    O = np.asarray(out["object_orientation"], dtype=np.float32)
    rows = lambda a: (np.asarray(a, dtype=np.float32) @ O).astype(np.float32)

    out["subject_joints_pos_rel2wrist"] = rows(out["subject_joints_pos_rel2wrist"])
    in_reach = out["in_reach_subject_joints_pos_rel2wrist"]
    if in_reach is not None and getattr(in_reach, "dtype", None) != object:
        out["in_reach_subject_joints_pos_rel2wrist"] = rows(in_reach)

    # 6D joint rotations: first two columns of each joint's 3x3 matrix, stored row by row (3, 2)
    rot6 = np.asarray(out["subject_joints_rot"]).reshape(-1, 3, 2)
    out["subject_joints_rot"] = np.einsum("ji,njk->nik", O, rot6).reshape(-1, 6).astype(np.float32)
    out["hand_frame"] = np.array("object")
    return out


def process_trial(trial, objects):
    """One hand-object pair (a dict of all_trials.json) to the arrays of its npz (in object frame)."""
    ir, oor = trial["irLabel"], trial["oorLabel"]
    is_labeled, is_in_reach = trial["isLabeledFrame"], trial["isInReachFrame"]

    obj_pos_world = torch.Tensor(trial["objectPoseWorld"]["position"])
    obj_rot_world = torch.Tensor(trial["objectPoseWorld"]["rotation"])
    joint_pos_world = torch.Tensor(trial["gestures"]["jointsPositionWorld"])
    joint_rot_world = torch.Tensor(trial["gestures"]["jointsRotationWorld"])

    # the object, posed as at the labelled frame, about its own origin
    obj_rot = unity_quat_to_matrix(obj_rot_world[is_labeled])
    obj_pcl = torch.einsum("nij,nmj->nmi", obj_rot, objects.get_pcl(trial["objectName"])[None])
    obj_bps = objects.encode_bps(obj_pcl.reshape(-1, 3))
    obj_trans = unity_to_python(torch.tensor([[0.0, 0.0, 0.0]]))

    # the hand at the labelled frame
    root = joint_pos_world[is_labeled, 0:1].squeeze(0)
    leaf = joint_pos_world[is_labeled, 1:].squeeze(0)
    hand_pts = hand_pointcloud(leaf, root)
    hand_rot_6d = rotation_matrix_to_6d(unity_quat_to_matrix(joint_rot_world[is_labeled, :].squeeze(0)))

    in_reach_hand = None
    if ir == 1 and oor == 1:
        root_reach = joint_pos_world[is_in_reach, 0:1].squeeze(0)
        leaf_reach = joint_pos_world[is_in_reach, 1:].squeeze(0)
        in_reach_hand = hand_pointcloud(leaf_reach, root_reach).numpy()
        obj_trans = unity_to_python((obj_pos_world[is_in_reach] - root_reach).float())

    arrays = dict(
        object_name=trial["objectName"],
        object_orientation=obj_rot.squeeze().numpy(),
        object_pointcloud=obj_pcl[0].numpy(),
        object_bps=obj_bps.numpy(),
        object_translation=obj_trans.numpy().reshape(-1, 3),
        subject_joints_pos_rel2wrist=hand_pts.numpy(),
        subject_joints_rot=hand_rot_6d.numpy(),
        in_reach_subject_joints_pos_rel2wrist=in_reach_hand,
        ir_label=ir,
        oor_label=oor,
    )
    return to_object_frame(arrays)


def link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def save_path(out_root, user, target, json_idx, trial_idx, ir, oor, object_name):
    return (
        Path(out_root)
        / user
        / f"{target}_{json_idx}"
        / f"t_{trial_idx}"
        / f"features_ir_{ir}_oor_{oor}_{object_name}.npz"
    )


def preprocess_dataset(raw_root, out_root, copies=3):
    """Preprocess every all_trials.json under `raw_root` into `out_root`."""
    raw_root, out_root = Path(raw_root).resolve(), Path(out_root).resolve()
    if not raw_root.is_dir():
        raise SystemExit(f"Not found: {raw_root}")
    if out_root.exists() and any(out_root.iterdir()):
        raise SystemExit(f"{out_root} is not empty; remove it or pick another output folder")

    objects = UnityObjects()
    out_root.mkdir(parents=True, exist_ok=True)

    total = n_pos = n_dup = skipped = 0
    for user_dir in sorted(d for d in raw_root.iterdir() if d.is_dir()):
        for obj_dir in sorted(d for d in user_dir.iterdir() if d.is_dir()):
            for json_idx, json_file in enumerate(sorted(obj_dir.glob("**/all_trials.json"))):
                with open(json_file, "r") as f:
                    trials = json.load(f)
                for trial in trials:
                    ir, oor, trial_idx = trial["irLabel"], trial["oorLabel"], trial["trialIndex"]
                    if ir == 2 or oor == 2:
                        continue  # not_sure samples are excluded from training/evaluation
                    try:
                        arrays = process_trial(trial, objects)
                    except Exception as e:
                        print(f"Skip {user_dir.name}/{obj_dir.name} t_{trial_idx}: {e}")
                        skipped += 1
                        continue

                    path = save_path(
                        out_root, user_dir.name, obj_dir.name, json_idx, trial_idx, ir, oor, trial["objectName"]
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(path, **arrays)
                    total += 1

                    if ir == 1 and oor == 1:
                        n_pos += 1
                        for k in range(1, copies):
                            link_or_copy(path, path.with_name(f"{path.stem}_dup{k}.npz"))
                            n_dup += 1
        print(f"{user_dir.name}: {total} npz (+ {n_dup} positive copies) so far")

    print(
        f"Saved {total} npz ({n_pos} positives + {n_dup} copies) under {out_root}"
        + (f", skipped {skipped}" if skipped else "")
    )
