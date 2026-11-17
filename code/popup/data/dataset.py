import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

import numpy as np
from torch.utils.data import ConcatDataset, Dataset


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

def build_dataset(cfg, data_mode):
    """All of the scenario's datasets (cfg.datasets) for one split, "train" or "val", as one dataset."""
    datasets = []
    for dataset in cfg.datasets:
        datasets.append(InferDataset(
            cfg.grab_path if dataset == "grab" else cfg.hog_path,
            subjects=cfg.split[f"{data_mode}_{dataset}_subjects"], objects=cfg.split[f"{data_mode}_{dataset}_objects"],
            data_mode=data_mode, dataset=dataset,
        ))
        logging.info(f"Loaded {dataset} {data_mode} with {len(datasets[-1])}")
    return ConcatDataset(datasets)


# unity data collection
class InferDataset(Dataset):
    def __init__(
        self, data_path, subjects: List = None, objects: List = None, data_mode: str = None, dataset: str = None
    ):
        super(InferDataset, self).__init__()
        print(f"Loading data from {data_path}")
        self.data_path = Path(data_path)
        self.objects = objects
        self.subjects = [] if subjects is None else subjects

        self.data_mode = data_mode

        self.data = {'path': [], 'object': []}
        self.trial_list = self.split_trials_by_ratio(train_ratio=0.8)  # split trials by ratio
        self.collect_npz_files(dataset, data_mode)

        self.dataset = dataset

        # Read every sample once, here: the model is small enough that reading the npz files
        # in every epoch, not the GPU, set the training speed. Only what __getitem__ returns
        # is kept (about 17 KB a sample), and the samples come back exactly as read.
        with ThreadPoolExecutor(max_workers=8) as pool:
            self.samples = list(pool.map(self.load_sample, range(len(self.data["path"]))))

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
                npz_files = sorted(set(npz_files_pos + npz_files_neg))
                for npz in npz_files:
                    object_path = npz.stem
                    matching_obj = next((obj for obj in self.objects if obj in object_path), None)
                    if matching_obj:
                        self.data['path'].append(npz)
                        if npz.name.startswith("features_ir_1_oor_1"):
                            count_pos += 1
                        else:
                            count_neg += 1
            print(f"Number of positive samples: {count_pos}")
            print(f"Number of negative samples: {count_neg}")
        elif dataset == "grab":
            count_neg = 0
            for trial in self.trial_list:
                npz_files = sorted(trial.rglob("features*.npz"))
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
        return dict(self.samples[index])

    def load_sample(self, index):
        data_path = self.data['path'][index]
        features = np.load(data_path, allow_pickle=True)

        hand_joints = features["subject_joints_pos_rel2wrist"]
        if hand_joints.shape == (20, 3):
            hand_joints = np.concatenate([np.zeros((1, 3)), hand_joints], axis=0)  # add the wrist

        obj_bps = features["object_bps"]

        if self.dataset == 'hog':
            label = features["oor_label"]
        elif self.dataset == 'grab':
            if "negative" in data_path.name:
                label = 0
            else:
                label = 1
            hand_joints = transform_hand_to_object_frame(
                hand_joints, features["object_orientation"], features["object_translation"]
            )

        subject = data_path.parts[-4]         # 's2'
        trial_id = f"{subject}/{data_path.parts[-3]}"

        data_sample = {
            "path": str(data_path),
            "object": str(features['object_name']),
            "sbj_joint_pos": hand_joints.astype(np.float32),                  # (21, 3)
            "obj_bps_wo_trans": obj_bps.astype(np.float32),          #(4096)
            "label": label,
            "trial_id": trial_id
        }
        return data_sample

    def __len__(self):
        return len(self.data['path'])
