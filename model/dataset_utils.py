"""
Loading the hand-object dataset for visualization.
Used by visualize_npz_aitviewer.py and the scripts in visualization/.
"""
from collections import namedtuple
from collections.abc import Mapping
from pathlib import Path
import json
import numpy as np
import torch

_MODEL_DIR = Path(__file__).resolve().parent

# Unity's left-handed frame to the right-handed one used here, by mirroring x.
# T_QUAT_UNITY2PYTHON applies the same mirror to (w, x, y, z) quaternions.
R_UNITY2PYTHON = torch.tensor([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
T_QUAT_UNITY2PYTHON = torch.eye(4)
T_QUAT_UNITY2PYTHON[1:, 1:] = -R_UNITY2PYTHON


def get_object_rotation_matrix(quat_unity, T_quat_unity2python):
    from app.misc import quaternion_to_matrix
    quat_unity = quat_unity[:, [3, 0, 1, 2]]
    quat_python = torch.einsum("ij,nj->ni", T_quat_unity2python, quat_unity)
    return quaternion_to_matrix(quat_python)


# 21-joint hand skeleton connections (start, end) indices
HAND_SKELETON_LINES = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [0, 9], [9, 10], [10, 11], [11, 12],
    [0, 13], [13, 14], [14, 15], [15, 16],
    [0, 17], [17, 18], [18, 19], [19, 20],
]


def load_npz_sample(npz_path):
    """Load one NPZ and return hand_pts (21,3), obj_pcl (1024,3), obj_trans (3,) as numpy."""
    data = np.load(npz_path, allow_pickle=True)
    hand = np.asarray(data["subject_joints_pos_rel2wrist"], dtype=np.float32)
    obj_pcl = np.asarray(data["object_pointcloud"], dtype=np.float32)
    obj_trans = np.asarray(data["object_translation"], dtype=np.float32).reshape(3)
    return hand, obj_pcl, obj_trans


# --------------------------------------------------------------------------------------
# Trials: batched, independent of the working directory.


class ObjectMeshes(Mapping):
    """The PLY meshes of one folder by object name, each read when first used: {"verts", "faces"}."""

    def __init__(self, folder, prefix=0):
        """prefix: leading characters of the file names that are not part of the object's name."""
        self.paths = {p.stem[prefix:].replace("_", "").lower(): p for p in sorted(folder.glob("*.ply"))}
        self.meshes = {}

    def __getitem__(self, name):
        if name not in self.meshes:
            import trimesh
            mesh = trimesh.load_mesh(self.paths[name])
            self.meshes[name] = {"verts": np.asarray(mesh.vertices, dtype=np.float32), "faces": np.asarray(mesh.faces)}
        return self.meshes[name]

    def __contains__(self, name):
        return name in self.paths

    def __iter__(self):
        return iter(self.paths)

    def __len__(self):
        return len(self.paths)


def load_object_sources():
    """
    The object meshes, as (files/object_meshes, files/object_meshes_hog).

    The study mixed objects from two sources: the first covers 25 of the 30 objects and
    the second the remaining 5 (crackerbox, plate, smartphone, pottedmeatcan, disklid).
    Both are needed; neither alone covers the dataset.
    """
    files = _MODEL_DIR / "files"
    return ObjectMeshes(files / "object_meshes"), ObjectMeshes(files / "object_meshes_hog", prefix=3)


def get_object_entry(sources, object_name):
    """Look the object up in the first source that has it."""
    for src in sources:
        if object_name in src:
            return src[object_name]
    known = sorted({k for src in sources for k in src})
    raise KeyError(
        f"Object '{object_name}' has no mesh in files/object_meshes or files/object_meshes_hog.\n"
        f"Known objects: {', '.join(known)}"
    )


Trial = namedtuple(
    "Trial",
    "hand obj_rot obj_trans object_name entry oor_frame ir_frame"
    " ir_label oor_label is_target",
)


def _first_true(mask):
    """Index of the first True in a per-frame boolean mask, or None if it has none."""
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    return int(idx[0]) if len(idx) else None


def load_trial(json_path, trial_idx, sources):
    """
    Load one trial as a Trial: per-frame arrays plus the two phase frames and labels.

    hand (T, 21, 3) and obj_trans (T, 3) are relative to the wrist. The object comes back
    as its rotations obj_rot (T, 3, 3), so it can be drawn as a mesh. entry is the object's record from `sources` (load_object_sources).

    A trial is recorded as one continuous take spanning both phases of Figure 3: the
    participant first grasps at the object while it is out of reach (isLabeledFrame),
    then the object is moved within reach and the posture is refined (isInReachFrame).
    """
    json_path = Path(json_path)
    with open(json_path, "r") as f:
        trials = json.load(f)
    if trial_idx >= len(trials):
        raise IndexError(f"trial {trial_idx} is out of range: {json_path.name} has {len(trials)} trial(s)")

    trial = trials[trial_idx]
    object_name = trial["objectName"]
    obj_pos_world = torch.Tensor(trial["objectPoseWorld"]["position"])
    obj_rot_world = torch.Tensor(trial["objectPoseWorld"]["rotation"])
    joint_pos_world = torch.Tensor(trial["gestures"]["jointsPositionWorld"])

    # Hand joints relative to the wrist, with the wrist itself prepended as the root.
    root = joint_pos_world[:, 0:1]
    leaf = torch.einsum("ij,tnj->tni", R_UNITY2PYTHON, joint_pos_world[:, 1:] - root)
    hand_pts = torch.cat([torch.zeros(leaf.shape[0], 1, 3), leaf], dim=1)

    obj_rot = get_object_rotation_matrix(obj_rot_world, T_QUAT_UNITY2PYTHON)
    obj_trans = torch.einsum("ij,tj->ti", R_UNITY2PYTHON, obj_pos_world - root.squeeze(1))

    return Trial(
        hand=hand_pts.numpy(),
        obj_rot=obj_rot.numpy(),
        obj_trans=obj_trans.numpy(),
        object_name=object_name,
        entry=get_object_entry(sources, object_name),  # fail early, before a viewer opens
        oor_frame=_first_true(trial["isLabeledFrame"]),
        ir_frame=_first_true(trial["isInReachFrame"]),
        ir_label=trial["irLabel"],
        oor_label=trial["oorLabel"],
        is_target=object_name == trial["targetObjectName"],
    )
