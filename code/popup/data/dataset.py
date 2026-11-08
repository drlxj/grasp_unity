import glob
import json
from pathlib import Path
import pickle as pkl
from collections import defaultdict
import random
from typing import NamedTuple, List

import numpy as np
import torch
from tqdm import tqdm
import trimesh
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

from ..utils.parallel_map import parallel_map




def get_sbj_to_obj_act(path_template, grab_path, subjects, objects, actions):
    subject_to_obj_act = defaultdict(list)
    for subject in subjects:
        obj_acts = list(grab_path.glob(path_template.format(subject=subject, object="*", action="*")))
        for obj_act in obj_acts:
            obj_act = str(obj_act.name).split("_")
            obj = obj_act[0]
            act = "_".join(obj_act[1:])

            valid_action = True
            if actions is not None and len(actions) > 0:
                for exclude_action in actions:
                    if act in exclude_action:
                        valid_action = False
                        break

            if (objects is None or (len(objects) > 0 and obj in objects)) and valid_action:
                subject_to_obj_act[subject].append((obj, act))

    return subject_to_obj_act
    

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
        # dataset_objects = list((self.data_path / "object_keypoints").glob("*.npz"))
        # self.dataset_objects = [object_name.stem for object_name in dataset_objects]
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
                # Get all positive files and filter for t0 paths
                npz_files_pos = list(trial.rglob("features_ir_1_oor_1*.npz"))
                npz_files_neg = list(trial.rglob("features_ir_0_oor_0*.npz"))
                npz_files = list(set(npz_files_pos + npz_files_neg)) # TODO: uncomment this
                # if data_mode == 'val':
                #     npz_files = list(set(npz_files_pos + npz_files_neg))
                # elif data_mode == 'train':
                #     npz_files = list(set(npz_files_neg))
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
            # for sbj in self.subjects:
            #     npz_files = list((self.data_path / sbj).rglob("**/feature*.npz"))
            #     for npz in npz_files:
            #         object_path = npz.parents[1].name
            #         matching_obj = next((obj for obj in self.objects if obj in object_path), None)
            #         if matching_obj:
            #             self.data['path'].extend([npz])
            #             self.data['object'].extend([matching_obj])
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
        # if self.data_mode == 'train':
        #     if features["in_reach_subject_joints_pos_rel2wrist"].shape == (21, 3):
        #         hand_joints = features["in_reach_subject_joints_pos_rel2wrist"]
        #     else:
        #         hand_joints = features["subject_joints_pos_rel2wrist"]
        # else:
        #     hand_joints = features["subject_joints_pos_rel2wrist"]
        
            
        # hand_pos = features["subject_joints_pos_rel2wrist"]
        # hand_rot = features["subject_joints_rot"]
        # hand_joints = np.concatenate([hand_pos, hand_rot], axis=1)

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
        trial_index = data_path.parts[-2]
        trial_id = f"{subject}/{data_path.parts[-3]}"
        
        # # If trial_index is not 't_0', replace it with 't_0' in data_path
        # if trial_index != 't_0':
        #     # Replace trial_index with t_0 in data_path
        #     # Create new path with t_0 instead of current trial_index
        #     path_parts = list(data_path.parts)
        #     path_parts[-2] = 't_0'  # Replace the trial_index part
        #     target_object = path_parts[-3].split("_")[0]
        #     path_parts[-1] = f"features_ir_1_oor_1_{target_object}.npz"
        #     pos_data_path = Path(*path_parts)
        #     if not pos_data_path.exists():
        #         print(f"Path {pos_data_path} does not exist")
        #     pos_features = np.load(pos_data_path, allow_pickle=True, mmap_mode='r')
        #     pos_hand_joints = pos_features["subject_joints_pos_rel2wrist"]
        #     pos_obj_point_cloud = pos_features["object_pointcloud"]
        #     pos_obj_bps = pos_features["object_bps"]
        #     pos_label = pos_features["oor_label"]
        #     is_ignore = False
        # else:
        #     pos_data_path = data_path
        #     pos_hand_joints = hand_joints
        #     pos_obj_point_cloud = obj_point_cloud
        #     pos_obj_bps = obj_bps
        #     pos_label = label
        #     is_ignore = True        
        
        data_sample = {
            "path": str(data_path),
            "object": str(features['object_name']),
            "sbj_joint_pos": hand_joints.astype(np.float32),                  # (21, 3)
            "obj_point_cloud": obj_point_cloud.astype(np.float32),            # (1024, 3)
            # "sbj_joint_pos": (hand_joints_object_frame - hand_joints_object_frame[0]).astype(np.float32),   
            # "obj_point_cloud": object_pcl_object_frame.astype(np.float32),            # (1024, 3)               # (21, 3)
            "obj_bps_wo_trans": obj_bps.astype(np.float32),          #(4096)
            # "obj_translation": obj_translation.astype(np.float32),           # (3,)
            "obj_translation": np.zeros((3,), dtype=np.float32),  # (3,) - not used in inference
            "label": label,
            "domain_label": np.zeros(1) if self.dataset == "grab" else np.ones(1),
            # "pos_hand_joints": pos_hand_joints.astype(np.float32),
            # "pos_obj_point_cloud": pos_obj_point_cloud.astype(np.float32),
            # "pos_obj_bps_wo_trans": pos_obj_bps.astype(np.float32),
            # "pos_label": pos_label,
            # "is_ignore": is_ignore,
            "trial_id": trial_id
        }
        return data_sample

    def __len__(self):
        return len(self.data['path'])
    

# class DomainDataset(Dataset):
#     def __init__(
#         self, cfg, data_path, subjects: List = None, objects: List = None, actions: List = None,
#         data_mode: str = None, dataset: str = None
#     ):
#         super(DomainDataset, self).__init__()
#         print(f"Loading data from {data_path}")
#         self.data_path = Path(data_path)
#         self.objects = objects
#         self.actions = actions
#         self.subjects = [] if subjects is None else subjects

#         self.data = {'path': [], 'object': []}
#         # self.subjects = ['s10']

#         for sbj in self.subjects:
#             if dataset == 'grab':
#                 npz_files = list((self.data_path / sbj).rglob("**/features_0*.npz"))
#             else:
#                 npz_files = list((self.data_path / sbj).rglob("features.npz"))
#             for npz in npz_files:
#                 object_path = npz.parents[1].name
#                 matching_obj = next((obj for obj in objects if obj in object_path), None)
#                 if matching_obj:
#                     self.data['path'].append(npz)
#                     self.data['object'].append(matching_obj)

#         self.cfg = cfg
#         dataset_objects = list((self.data_path / "object_keypoints").glob("*.npz"))
#         self.dataset_objects = [object_name.stem for object_name in dataset_objects]
#         self.dataset = dataset

#     def __getitem__(self, index):
#         data_path = self.data['path'][index]
#         features = np.load(data_path, allow_pickle=True, mmap_mode='r')
#         hand_joints = features["subject_joints_pos_rel2wrist"]
#         # root_joints = np.zeros((1, 3))
#         # sbj_joint_pos = np.concatenate([root_joints, hand_joints], axis=0).astype(np.float32)

#         if hand_joints.shape[0] == 20:
#             hand_joints = np.concatenate([np.zeros((1, 3)), hand_joints], axis=0)


#         label = features["oor_label"] 

#         obj_point_cloud = features["object_pointcloud"]
#         obj_translation = features["object_translation"]
#         obj_bps = features["object_bps"]
#         obj_orientation = features['object_orientation']

#         data_sample = {
#             "path": str(data_path),
#             "object": self.data['object'][index],
#             "sbj_joint_pos": hand_joints.astype(np.float32),  # (22, 3)
#             "obj_orientation": obj_orientation.astype(np.float32),  # (3, 3)  
#             "obj_point_cloud": obj_point_cloud.astype(np.float32),            # (1024, 3)
#             "obj_bps_wo_trans": obj_bps.astype(np.float32),          #(4096)
#             "obj_translation": obj_translation.astype(np.float32),           # (3,)
#             "label": label,
#             "domain_label": np.zeros(1) if self.dataset == "grab" else np.ones(1)
#         }
#         return data_sample

#     def __len__(self):
#         return len(self.data['path'])