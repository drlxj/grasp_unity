from pathlib import Path
from typing import List

import numpy as np
from torch.utils.data import Dataset


def transform_hand_to_object_frame(hand_joints, object_R, object_T):
    """
    :param hand_joints: (21, 3) ndarray of hand joint positions in world frame
    :param object_R: (3, 3) ndarray, rotation matrix of object in world frame
    :param object_T: (3,) ndarray, translation of object in world frame
    :return: (21, 3) hand joint positions in object local frame
    """
    # Subtract object translation
    hand_centered = hand_joints - object_T[None, :]  # shape: (21, 3)

    # Apply inverse rotation (transpose of R)
    object_R_inv = object_R.T
    hand_in_object = hand_centered @ object_R_inv.T  # or use np.dot(hand_centered, object_R_inv)

    return hand_in_object

# unity data collection
class InferDataset(Dataset):
    def __init__(
        self, cfg, data_path, subjects: List = None, objects: List = None, actions: List = None,
        data_mode: str = None, dataset: str = None
    ):
        super(InferDataset, self).__init__()
        print(f"Loading data from {data_path}")
        self.data_path = Path(data_path)
        self.objects = objects
        self.actions = actions
        self.subjects = [] if subjects is None else subjects

        self.data_mode = data_mode

        self.data = {'path': [], 'object': []}
        self.trial_list = self.split_trials_by_ratio(train_ratio=0.8)  # split trials by ratio
        self.collect_npz_files(dataset, data_mode)

        self.cfg = cfg
        self.dataset = dataset

        print(f"Length of {data_mode} dataset: ", len(self.data["path"]))

    def split_trials_by_ratio(self, train_ratio=0.8):
        """
        Split trials by their folder names (each trial has 6 objects under it).
        Returns: two lists: train_trial_paths, test_trial_paths
        """
        all_trials = []
        for sbj in self.subjects:
            subject_path = Path(self.data_path) / sbj
            # assume each trial is a folder directly under subject_path
            trial_dirs = [p for p in subject_path.glob("*") if p.is_dir()]
            all_trials.extend(trial_dirs)

        all_trials = sorted(all_trials)
        np.random.seed(42)
        np.random.shuffle(all_trials)

        num_train = int(train_ratio * len(all_trials))
        if self.data_mode == "train":
            return all_trials[:num_train]
        elif self.data_mode == "val":
            return all_trials[num_train:]
        
    def collect_npz_files(self, dataset: str, data_mode: str = "train"):
        if dataset == "hog":
            count_pos = 0
            count_neg = 0
            for trial in self.trial_list:
                # positives (ir_1_oor_1) and negatives (ir_0_oor_0) of this session
                npz_files_pos = list(trial.rglob("features_ir_1_oor_1*.npz"))
                npz_files_neg = list(trial.rglob("features_ir_0_oor_0*.npz"))
                npz_files = list(set(npz_files_pos + npz_files_neg))
                count_pos += len(npz_files_pos)
                count_neg += len(npz_files_neg)
                for npz in npz_files:
                    object_path = npz.stem
                    matching_obj = next((obj for obj in self.objects if obj in object_path), None)
                    if matching_obj:
                        self.data['path'].append(npz)
            print(f"Number of positive samples: {count_pos}")
            print(f"Number of negative samples: {count_neg}")
        elif dataset == "grab":
            count_neg = 0
            for trial in self.trial_list:
                npz_files = list(trial.rglob("features*.npz"))
                for npz in npz_files:
                    object_path = npz.parents[1].name
                    matching_obj = next((obj for obj in self.objects if obj in object_path), None)
                    if matching_obj:
                        self.data['path'].append(npz)
                        self.data['object'].append(matching_obj)
                    if "negative" in npz.name:
                        count_neg += 1
            print(f"Number of positive samples: {len(self.data['path']) - count_neg}")
            print(f"Number of negative samples: {count_neg}")

    def __getitem__(self, index):
        data_path = self.data['path'][index]
        features = np.load(data_path, allow_pickle=True, mmap_mode='r')

        hand_joints = features["subject_joints_pos_rel2wrist"]
        if hand_joints.shape == (20, 3):
                hand_joints = np.concatenate([np.zeros((1, 3)), features["subject_joints_pos_rel2wrist"]], axis=0)

        obj_point_cloud = features["object_pointcloud"]
        obj_translation = features["object_translation"]
        obj_bps = features["object_bps"]

        if self.dataset == 'hog':
            label = features["oor_label"]
        elif self.dataset == 'grab':
            if "negative" in data_path.name:
                label = 0
            else:
                label = 1
            hand_joints = transform_hand_to_object_frame(
                hand_joints, features["object_orientation"], obj_translation
            )

            obj_point_cloud = transform_hand_to_object_frame(
                obj_point_cloud + obj_translation, features["object_orientation"], obj_translation
            )

        subject = data_path.parts[-4]         # 's2'
        trial_id = f"{subject}/{data_path.parts[-3]}"

        data_sample = {
            "path": str(data_path),
            "object": str(features['object_name']),
            "sbj_joint_pos": hand_joints.astype(np.float32),                  # (21, 3)
            "obj_point_cloud": obj_point_cloud.astype(np.float32),            # (1024, 3)
            "obj_bps_wo_trans": obj_bps.astype(np.float32),          #(4096)
            "obj_translation": np.zeros((3,), dtype=np.float32),  # (3,) - not used in inference
            "label": label,
            "domain_label": np.zeros(1) if self.dataset == "grab" else np.ones(1),
            "trial_id": trial_id
        }
        return data_sample

    def __len__(self):
        return len(self.data['path'])
