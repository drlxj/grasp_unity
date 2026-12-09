"""
The Unity data collection (all_trials.json per capture) to one npz per hand-object pair.

Moved from grasp_unity/model (preprocess_all_dataset.py with the parts of dataset_utils.py
it used). Layout of the input:

    <raw_root>/<user>/<object>/**/all_trials.json

Each all_trials.json holds 6 hand-object pairs per trial: the target object and the 5
objects shown in its place. Output, one npz per pair:

    <out_root>/<user>/<target>_<json_idx>/t_<trial_idx>/features_ir_<ir>_oor_<oor>_<object>.npz
    <out_root>/not_sure/features_not_sure_<object>.npz      (label 2, never read by training)

The object point clouds and the BPS basis come from assets/unity_objects.npz, built from
grasp_unity/model/files/{obj.npz, obj_hog.npz, bps_new.npz}: obj.npz is looked up first,
obj_hog.npz holds the 20 objects obj.npz has not. Only each object's 1024-point cloud is
kept, which is all preprocessing reads.
"""
import json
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
            raise KeyError(f"Object '{name}' is not in {ASSETS.name}. Known objects: {', '.join(sorted(self.pcl))}")
        return self.pcl[name]

    def encode_bps(self, pcl):
        """
        BPS 'dists' of one point cloud (P, 3): per basis point, the distance to its nearest
        point, (4096,). What bps_torch(custom_basis=...).encode(pcl)["dists"] gives,
        without its chamfer_distance / pytorch3d dependencies.
        """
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


def process_trial(trial, objects):
    """One hand-object pair (a dict of all_trials.json) to the arrays of its npz."""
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
    if ir == 1 and oor == 1:  # positives: the hand once the object is within reach, and the object about that wrist
        root_reach = joint_pos_world[is_in_reach, 0:1].squeeze(0)
        leaf_reach = joint_pos_world[is_in_reach, 1:].squeeze(0)
        in_reach_hand = hand_pointcloud(leaf_reach, root_reach).numpy()
        obj_trans = unity_to_python((obj_pos_world[is_in_reach] - root_reach).float())

    return dict(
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


def save_path(out_root, user, target, json_idx, trial_idx, ir, oor, object_name):
    """
    The session folder is named after its target object; the file after the object of
    this pair, which is what the training code filters objects by.
    """
    if ir == 2 or oor == 2:
        return Path(out_root) / "not_sure" / f"features_not_sure_{object_name}.npz"
    return Path(out_root) / user / f"{target}_{json_idx}" / f"t_{trial_idx}" / f"features_ir_{ir}_oor_{oor}_{object_name}.npz"


def preprocess_unity(raw_root, out_root, target_only=False):
    """Every all_trials.json under raw_root to npz files under out_root. --target-only keeps the target pair only."""
    raw_root, out_root = Path(raw_root), Path(out_root)
    if not raw_root.is_dir():
        raise SystemExit(f"Not found: {raw_root}")
    objects = UnityObjects()
    out_root.mkdir(parents=True, exist_ok=True)

    total = skipped = 0
    for user_dir in sorted(d for d in raw_root.iterdir() if d.is_dir()):
        for obj_dir in sorted(d for d in user_dir.iterdir() if d.is_dir()):
            for json_idx, json_file in enumerate(sorted(obj_dir.glob("**/all_trials.json"))):
                with open(json_file, "r") as f:
                    trials = json.load(f)
                for trial in trials:
                    if target_only and trial["objectName"] != trial["targetObjectName"]:
                        continue
                    ir, oor, trial_idx = trial["irLabel"], trial["oorLabel"], trial["trialIndex"]
                    try:
                        arrays = process_trial(trial, objects)
                    except Exception as e:
                        print(f"Skip {user_dir.name}/{obj_dir.name} t_{trial_idx}: {e}")
                        skipped += 1
                        continue
                    path = save_path(out_root, user_dir.name, obj_dir.name, json_idx, trial_idx, ir, oor, trial["objectName"])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(path, **arrays)
                    total += 1
        print(f"{user_dir.name}: {total} npz so far")
    print(f"Saved {total} npz under {out_root}" + (f", skipped {skipped}" if skipped else ""))
