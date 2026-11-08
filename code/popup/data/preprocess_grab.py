"""
Code to preprocess annotations for the GRAB dataset.
"""
import argparse
import json
from copy import deepcopy
from multiprocessing import set_start_method
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import smplx
from smplx.lbs import batch_rodrigues
import tomlkit
import torch
import tqdm
import trimesh
from bps_torch.bps import bps_torch
from pytorch3d.io import load_ply
from pytorch3d.transforms import matrix_to_rotation_6d, axis_angle_to_matrix, matrix_to_axis_angle, RotateAxisAngle
from pytorch3d.structures import Meshes
from pytorch3d.ops import sample_points_from_meshes

from ..utils.preprocess import tensor_to_cpu, combine_keypoint_pos, rotate, rotmul,\
    get_sequences_list, params_to_torch, filter_rh_contact_frames, \
    prepare_params, parse_npz, trimesh_load
from .grab_object_model import ObjectModel
from ..utils.train_tools import point2point_signed

# import os
# os.environ['DISPLAY'] = ':10.0' 

import json


def preprocess(cfg):
    set_start_method('spawn')

    sequences = get_sequences_list(
        "grab", cfg.input_path, objects=cfg.preprocess_grab["objects"], subjects=cfg.preprocess_grab["subjects"]
    )

    bps_fname = Path("data/bps_new.npz")
    bps_basis = torch.from_numpy(np.load(bps_fname)['basis']).to(torch.float32)
    bps = bps_torch(bps_type="custom", custom_basis=bps_basis)

    for sequence in tqdm.tqdm(sequences, total=len(sequences), ncols=80):
        # Parse original grab annotations
        grab_seq_data = parse_npz(sequence)

        seq_subject = str(grab_seq_data["sbj_id"])
        seq_action = "_".join(sequence.stem.split("_")[1:])
        seq_object = str(grab_seq_data["obj_name"])

        n_comps  = grab_seq_data['n_comps']

        frame_mask = filter_rh_contact_frames(grab_seq_data) 

        # initial fps is 120, downsampled is 30 or 10
        if cfg.preprocess_grab["downsample"] != "None":
            downsample_mask = np.zeros_like(frame_mask)
            if cfg.preprocess_grab["downsample"] == "10fps":
                downsample_mask[::12] = True
            else:
                downsample_mask[::4] = True
            frame_mask = np.logical_and(frame_mask, downsample_mask)
        T = frame_mask.sum()

        # if no frame is selected continue to the next sequence
        if T < 1:
            continue

        ## right hand 
        rh_params = prepare_params(grab_seq_data["rhand"]["params"], frame_mask)
        rh_mesh = str(cfg.input_path / grab_seq_data["rhand"]["vtemp"])
        rh_mesh = trimesh_load(rh_mesh)
        rh_vtemp = np.array(rh_mesh.vertices)
        rh_m = smplx.create(model_path=str(cfg.SMPLX_PATH), model_type='mano', is_rhand=True, v_template=rh_vtemp,
                            num_pca_comps=n_comps, flat_hand_mean=True, batch_size=T)
        rh_tensor = params_to_torch(rh_params)
        rh_output = rh_m(**rh_tensor) # vertices, joints, full_pose=None, global_orient, transl, v_shaped=None, betas, hand_pose

        ## object
        obj_params = prepare_params(grab_seq_data["object"]["params"], frame_mask)
        obj_template_mesh = trimesh_load(str(cfg.input_path / grab_seq_data["object"]["object_mesh"]))
        obj_template_vtemp = np.array(obj_template_mesh.vertices)
        obj_full_model = ObjectModel(v_template=obj_template_vtemp, batch_size=T, 
                                     vnormals_template=obj_template_mesh.vertex_normals)
        obj_full_params = params_to_torch(obj_params)

        obj_params_wo_transl = deepcopy(obj_full_params)
        obj_params_wo_transl['transl'] = torch.zeros_like(obj_full_params['transl'])
        obj_output_wo_transl = obj_full_model(**obj_params_wo_transl)
        obj_full_verts_wo_transl = obj_output_wo_transl.vertices

        # ## subject
        # sbj_mesh = str(cfg.input_path / grab_seq_data["body"]["vtemp"])
        # sbj_vtemp = trimesh_load(sbj_mesh).vertices
        # sbj_m = smplx.create(model_path=str(cfg.SMPLX_PATH),
        #                      model_type='smplx',
        #                      gender=grab_seq_data['gender'],
        #                      num_pca_comps=n_comps,
        #                      v_template=sbj_vtemp,
        #                      batch_size=T)
        # sbj_parms = prepare_params(grab_seq_data["body"]["params"], frame_mask)
        # sbj_tensor = params_to_torch(sbj_parms)
        # verts_sbj = sbj_m(**sbj_tensor).vertices
        # sbj_global_orient_aa = sbj_tensor['global_orient']
        # sbj_global_orient_mat = axis_angle_to_matrix(sbj_global_orient_aa)
        
        
        rotation_matrices = [torch.eye(3)]
        if cfg.mode == "train" and cfg.is_augmentation:
            n_rotation = cfg.n_rotation
            aug_rotation_matrices = generate_multiple_random_rotations(n_rotation-1)
            rotation_matrices.extend(aug_rotation_matrices)

        for rot_idx, rot_mat in enumerate(rotation_matrices):

            # ============ 1 extract features for subject
            # ===== 1.1 hand rotation
            rh_glb_orient_aa = rh_output.global_orient # tensor_to_cpu(rh_output.global_orient)
            rh_glb_orient_mat = axis_angle_to_matrix(rh_glb_orient_aa)
            rh_glb_orient_mat_rotated = torch.einsum("ij,tjk->tik", rot_mat, rh_glb_orient_mat)
            # rh_glb_orient_6d = matrix_to_rotation_6d(rh_glb_orient_mat_rotated)
            # # TODO: check if global or local
            rh_leaf_joint_rot_aa = rh_output.hand_pose.reshape(-1, 3) #tensor_to_cpu(rh_output.hand_pose.reshape(-1, 3)) 
            rh_leaf_joint_rot_mat = axis_angle_to_matrix(rh_leaf_joint_rot_aa)
            rh_leaf_joint_rot_mat_rotated = torch.einsum("ij,tjk->tik", rot_mat, rh_leaf_joint_rot_mat)


            # ===== 1.2 hand position
            rh_verts = rh_output.vertices #tensor_to_cpu(rh_output.vertices) 
            rh_joints = rh_output.joints #tensor_to_cpu(rh_output.joints)

            rh_verts_rel2wrist_rotated = torch.einsum("ij,tnj->tni", rot_mat, rh_verts - rh_joints[:, 0:1])
            tip_indices = [744, 320, 443, 554, 671]  # (Thumb, index, middle, ring, pinky)
            rh_joints_rel2wrist = combine_keypoint_pos(
                rh_joints - rh_joints[:, 0:1], # (N, 16, 3)
                rh_verts[:, tip_indices] - rh_joints[:, 0:1] # (N, 5, 3)
            )  # (N, 20, 3)
            rh_joints_rel2wrist_rotated = torch.einsum("ij,tnj->tni", rot_mat, rh_joints_rel2wrist)

            rh_joints_all_rel2wrist = torch.cat((torch.zeros((T, 1, 3)), rh_joints_rel2wrist_rotated), axis=1)  # Shape: (T, 21, 3)
            rh_joints_all_rel2wrist_rotated = torch.einsum("ij,tnj->tni", rot_mat, rh_joints_all_rel2wrist)

            # ============ 2 extract features for object
            # parse obj parameters from annotations
            obj_tensor = params_to_torch(obj_params)
            # obj_rot_mat = axis_angle_to_matrix(obj_tensor["global_orient"])
            obj_rot_mat = batch_rodrigues(obj_tensor["global_orient"].view(-1, 3)).view([-1, 3, 3])
            obj_orient_mat_rotated = torch.einsum("ij,tjk->tik", rot_mat, obj_rot_mat.transpose(2, 1))
            obj_rot_6d = matrix_to_rotation_6d(obj_orient_mat_rotated)

            # sampled_indices = np.random.choice(obj_full_verts_wo_transl.shape[1], cfg.obj_keypoints_npoints, replace=False)
            # obj_sampled_verts_wo_transl = obj_full_verts_wo_transl[:, sampled_indices, :]
            # obj_sampled_verts_wo_transl_rotated = torch.einsum("ij,tnj->tni", rot_mat_i, obj_sampled_verts_wo_transl)
            
            _, faces = load_ply(str(cfg.input_path / grab_seq_data["object"]["object_mesh"]))
            faces = faces.unsqueeze(0).expand(T, -1, -1)
            obj_meshes = Meshes(verts=obj_full_verts_wo_transl, faces=faces)
            obj_sampled_points_wo_transl, obj_sampled_normals = sample_points_from_meshes(
                obj_meshes, num_samples=cfg.obj_keypoints_npoints, return_normals=True)
            obj_sampled_points_wo_transl_rotated = torch.einsum("ij,bnj->bni", rot_mat, obj_sampled_points_wo_transl)
            obj_sampled_normals_rotated = torch.einsum("ij,bnj->bni", rot_mat, obj_sampled_normals)
            
            # obj_bps_rotated = bps.encode(obj_sampled_points_wo_transl_rotated, feature_type=["dists"])["dists"].cpu()

            obj_rel_translation = obj_tensor['transl']  - rh_joints[:, 0]
            obj_rel_translation = torch.einsum("ij,tj->ti", rot_mat, obj_rel_translation)

            obj_sampled_points_rotated = obj_sampled_points_wo_transl_rotated + obj_rel_translation.unsqueeze(1) # (T, cfg.obj_keypoints_npoints, 3)

            # obj_contact_label = grab_seq_data['contact']['object'][frame_mask]

            # ============ 3 distance features
            all_sbj_joints_pos = torch.cat((torch.zeros((obj_sampled_points_rotated.shape[0], 1, 3)), 
                                            rh_joints_rel2wrist_rotated), axis=1)  # Shape: (T, n_joints, 3)
            distances = torch.linalg.norm(obj_sampled_points_rotated.unsqueeze(2) - all_sbj_joints_pos.unsqueeze(1), dim=-1)  # Shape: (T, n_verts, n_joints)

            closest_indices = torch.topk(-distances, k=10, dim=1).indices  # Shape: (T, 10, n_joints)
            closest_points = torch.gather(
                obj_sampled_points_rotated.unsqueeze(2).expand(-1, -1, distances.shape[-1], -1),  # Shape: (T, n_verts, n_joints, 3)
                dim=1,
                index=closest_indices.unsqueeze(-1).expand(-1, -1, -1, obj_sampled_points_rotated.shape[-1])  # Shape: (T, 10, n_joints, 3)
            )  # Shape: (T, 10, n_joints, 3)

            # Calculate distance fields (vector from joint to object points)
            distance_fields = (closest_points - all_sbj_joints_pos.unsqueeze(1)).reshape((T, 21, 10, 3))  # Shape: (T, n_joints, 10, 3)

            # # penetration
            # o2h_gt, h2o_signed_gt, _ = point2point_signed(rh_verts_rel2wrist_rotated, obj_sampled_points_rotated, y_normals=obj_sampled_points_rotated)
            # print(sum(sum(h2o_signed_gt < 0)))

            # sbj_global_orient_mat_rotated = torch.einsum("ij,tjk->tik", rot_mat, sbj_global_orient_mat)
            # # rotation_x_180 = torch.tensor([
            # #     [1,  0,  0],
            # #     [0, -1,  0],
            # #     [0,  0, -1]
            # # ]).float()
            # rh_glb_orient_mat_rotated = torch.einsum("tij,tkj->tik", rh_glb_orient_mat_rotated, sbj_global_orient_mat_rotated)
            # # rh_glb_orient_mat_rotated = torch.einsum("tij,jk->tik", rh_glb_orient_mat_rotated, rotation_x_180.T) 
            # rh_glb_orient_6d = matrix_to_rotation_6d(rh_glb_orient_mat_rotated) 
            # rh_joints_rel2wrist_rotated = torch.einsum("btj,bij->bti", rh_joints_rel2wrist_rotated, sbj_global_orient_mat_rotated)
            # # rh_joints_rel2wrist_rotated = torch.einsum("btj,ji->bti", rh_joints_rel2wrist_rotated, rotation_x_180.T)
            # rh_verts_rel2wrist_rotated = torch.einsum("btj,bij->bti", rh_verts_rel2wrist_rotated, sbj_global_orient_mat_rotated)
            # # rh_verts_rel2wrist_rotated = torch.einsum("btj,ji->bti", rh_verts_rel2wrist_rotated, rotation_x_180.T)
            # obj_rel_translation = torch.einsum("tj,tij->ti", obj_rel_translation, sbj_global_orient_mat_rotated)
            # # obj_rel_translation = torch.einsum("tj,ji->ti", obj_rel_translation, rotation_x_180.T)
            # obj_orient_mat_rotated = torch.einsum("bit, btj->bij", sbj_global_orient_mat_rotated, obj_orient_mat_rotated)
            # # obj_orient_mat_rotated = torch.einsum("it, btj->bij", rotation_x_180, obj_orient_mat_rotated)
            # obj_sampled_points_rotated = torch.einsum("btj,bij->bti", obj_sampled_points_rotated, sbj_global_orient_mat_rotated)
            # # obj_sampled_points_rotated = torch.einsum("btj,ji->bti", obj_sampled_points_rotated, rotation_x_180.T)
            # obj_sampled_points_wo_transl_rotated = torch.einsum("btj,bij->bti", obj_sampled_points_wo_transl_rotated, sbj_global_orient_mat_rotated)
            # # obj_sampled_points_wo_transl_rotated = torch.einsum("btj,ji->bti", obj_sampled_points_wo_transl_rotated, rotation_x_180.T)

            # verts_sbj_rotated = torch.einsum("btj,bji->bti", verts_sbj, sbj_global_orient_mat_rotated)
            # # verts_sbj_rotated = torch.einsum("btj,ji->bti", verts_sbj_rotated, rotation_x_180.T)

            camera_pose = torch.eye(3)
            # camera_pose = torch.tensor(euler([80, -15, 0], 'xzx'))
            camera_pose = torch.tensor(euler([90, 10, 0], 'xzx'))
            rotation_x_180 = torch.tensor([
                [1,  0,  0],
                [0, -1,  0],
                [0,  0, -1]
            ]).float()
            rh_glb_orient_mat_rotated = torch.einsum("it, btj->bij", camera_pose, rh_glb_orient_mat_rotated)
            rh_glb_orient_mat_rotated = torch.einsum("it, btj->bij", rotation_x_180, rh_glb_orient_mat_rotated) 
            rh_glb_orient_6d = matrix_to_rotation_6d(rh_glb_orient_mat_rotated) 
            rh_glb_orient_aa_rotated = matrix_to_axis_angle(rh_glb_orient_mat_rotated).squeeze(1)
            rh_leaf_joint_rot_mat_rotated = torch.einsum("it, btj->bij", camera_pose, rh_leaf_joint_rot_mat_rotated)
            rh_leaf_joint_rot_mat_rotated = torch.einsum("it, btj->bij", rotation_x_180, rh_leaf_joint_rot_mat_rotated)
            rh_leaf_joint_aa_rotated = matrix_to_axis_angle(rh_leaf_joint_rot_mat_rotated).squeeze(1)
            rh_joints_rel2wrist_rotated = torch.einsum("btj,ji->bti", rh_joints_rel2wrist_rotated, camera_pose.T)
            rh_joints_rel2wrist_rotated = torch.einsum("btj,ji->bti", rh_joints_rel2wrist_rotated, rotation_x_180.T)
            rh_verts_rel2wrist_rotated = torch.einsum("btj,ji->bti", rh_verts_rel2wrist_rotated, camera_pose.T)
            rh_verts_rel2wrist_rotated = torch.einsum("btj,ji->bti", rh_verts_rel2wrist_rotated, rotation_x_180.T)
            obj_rel_translation = torch.einsum("tj,ji->ti", obj_rel_translation, camera_pose.T)
            obj_rel_translation = torch.einsum("tj,ji->ti", obj_rel_translation, rotation_x_180.T)
            obj_orient_mat_rotated = torch.einsum("it, btj->bij", camera_pose, obj_orient_mat_rotated)
            obj_orient_mat_rotated = torch.einsum("it, btj->bij", rotation_x_180, obj_orient_mat_rotated)
            obj_sampled_points_rotated = torch.einsum("btj,ji->bti", obj_sampled_points_rotated, camera_pose.T)
            obj_sampled_points_rotated = torch.einsum("btj,ji->bti", obj_sampled_points_rotated, rotation_x_180.T)
            obj_sampled_points_wo_transl_rotated = torch.einsum("btj,ji->bti", obj_sampled_points_wo_transl_rotated, camera_pose.T)
            obj_sampled_points_wo_transl_rotated = torch.einsum("btj,ji->bti", obj_sampled_points_wo_transl_rotated, rotation_x_180.T)


            hand_bps_20 = bps.encode(rh_joints_rel2wrist_rotated, feature_type=["dists"])["dists"].cpu()
            hand_bps_21 = bps.encode(rh_joints_all_rel2wrist_rotated, feature_type=["dists"])["dists"].cpu()
            obj_bps_rotated = bps.encode(obj_sampled_points_wo_transl_rotated, feature_type=["dists"])["dists"].cpu()

            # ==================================================
            # Visualize the contact scene
            i = 0
            rh_verts_np = tensor_to_cpu(rh_verts_rel2wrist_rotated [i])
            rh_combined_pos_global_np = tensor_to_cpu(rh_joints_rel2wrist_rotated[i])
            obj_sampled_verts_rotated_np = tensor_to_cpu(obj_sampled_points_rotated[i])
            obj_sampled_vnormals_np = tensor_to_cpu(obj_sampled_normals_rotated[i])
            # sbj_verts_rotated_np = tensor_to_cpu(verts_sbj_rotated[i])

            # Create point clouds
            sbj_vertices_trimesh = trimesh.PointCloud(rh_verts_np)
            sbj_joints_trimesh = trimesh.PointCloud(rh_combined_pos_global_np)
            obj_pcl_trimesh = trimesh.PointCloud(obj_sampled_verts_rotated_np)
            # sbj_pcl_trimesh = trimesh.PointCloud(sbj_verts_rotated_np)
            
            # Create normals as line segments
            def create_normals_lines(vertices, normals, scale=0.01):
                normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
                endpoints = vertices + normals * scale
                lines = np.hstack([vertices, endpoints]).reshape(-1, 3)
                lines = lines.reshape(-1, 2, 3)
                return trimesh.load_path(lines), trimesh.PointCloud(endpoints)
            
            obj_normals_lines, endpoints = create_normals_lines(obj_sampled_verts_rotated_np, obj_sampled_vnormals_np)

            # scene = trimesh.Scene([sbj_vertices_trimesh, sbj_joints_trimesh, obj_pcl_trimesh])       # , obj_normals_lines    contact scene            scene.show()
            # Set color for obj_pcl_trimesh (e.g., blue)
            obj_pcl_trimesh.colors = np.tile([0, 0, 255, 255], (len(obj_pcl_trimesh.vertices), 1))  # RGBA

            # Set color for endpoints (e.g., red)
            endpoints.colors = np.tile([255, 0, 0, 255], (len(endpoints.vertices), 1))

            # # Create scene with colored geometries
            # scene = trimesh.Scene()
            # scene.add_geometry(obj_pcl_trimesh, node_name='object')
            # scene.add_geometry(endpoints, node_name='endpoints')
            # scene.show()

            #TODO: plot obj mesh, obj pcl, hand pcl
            pred_mesh = trimesh.load(f"/work/luox4/grab/tools/object_meshes/contact_meshes/{seq_object}.ply")
            pred_transform = torch.eye(4)
            pred_transform[:3, :3] = obj_orient_mat_rotated[0]
            # pred_transform[:3, 3] = obj_rel_translation[0].detach().cpu()
            pred_mesh.apply_transform(pred_transform)

            # Optional: create a coordinate axis mesh
            axis = trimesh.creation.axis(
                origin_size=0.01,   # size of the origin sphere
                axis_length=0.1,    # length of the axes
                axis_radius=0.001,  # radius of the axes cylinders
            )

            # scene = trimesh.Scene([pred_mesh, obj_pcl_trimesh, sbj_vertices_trimesh])
            scene = trimesh.Scene([pred_mesh, obj_pcl_trimesh, sbj_vertices_trimesh, axis])
            # scene.show()

            # ============ 4 Save data
            for t_i in range(T):
                output_path = cfg.output_path / f"{seq_subject}" / f"{seq_object}_{seq_action}" / f"t_{t_i}"
                output_path.mkdir(exist_ok=True, parents=True)
                np.savez(output_path / f"features_{rot_idx}.npz",
                        action=seq_action, 
                        subject=seq_subject,
                        subject_global_rot=tensor_to_cpu(rh_leaf_joint_aa_rotated[t_i]), # 6d global orientation (T, 6)
                        subject_joints_pos_rel2wrist=tensor_to_cpu(rh_joints_rel2wrist_rotated[t_i]), # joint postion rel2wrist (no wrist) (T, 20, 3),
                        subject_vertices_pos_rel2wrist=tensor_to_cpu(rh_verts_rel2wrist_rotated[t_i]), # vertices position rel2wrist (T, 778, 3)
                        hand_bps_20=tensor_to_cpu(hand_bps_20[t_i]), # (T, 4096)
                        hand_bps_21=tensor_to_cpu(hand_bps_21[t_i]), # (T, 4096)
                        object_name=seq_object, 
                        object_translation=tensor_to_cpu(obj_rel_translation[t_i]), # object position rel2wrist (T, 3)
                        object_orientation=tensor_to_cpu(obj_orient_mat_rotated[t_i]),  # (T, 6)
                        object_pointcloud=tensor_to_cpu(obj_sampled_points_wo_transl_rotated[t_i]), # GT object (T, cfg.obj_keypoints_npoints, 3)
                        # object_normals=tensor_to_cpu(obj_sampled_normals_rotated[t_i]), # GT object normals (T, cfg.obj_keypoints_npoints, 3)
                        object_bps=tensor_to_cpu(obj_bps_rotated[t_i]), # Input of object (T, 4096) 
                        # distance_fields=tensor_to_cpu(distance_fields[t_i]), # (T, n_joints, 10, 3)
                        # closest_indices=tensor_to_cpu(closest_indices[t_i].T), # (T, n_joints, 10)
                )



    # ============ 6 Save global info
    with (cfg.output_path / "metadata.json").open("w") as fp:
        cfg_dict = vars(cfg)
        for k, v in cfg_dict.items():
            if isinstance(v, Path):
                cfg_dict[k] = str(v)
        json.dump(cfg_dict, fp, indent=4)
    # ===========================================

def generate_multiple_random_rotations(n_rotations):
    # Set to store unique angle combinations
    seen = set()
    rotations = []

    while len(rotations) < n_rotations:
        # Generate random angles
        angle_z = torch.FloatTensor(1).uniform_(-60, 60).item()
        angle_x = torch.FloatTensor(1).uniform_(-10, 10).item()
        angle_y = torch.FloatTensor(1).uniform_(-10, 10).item()

        # Round angles to 2 decimals to avoid float noise
        key = (round(angle_z, 2), round(angle_x, 2), round(angle_y, 2))

        if key in seen:
            continue  # skip duplicates

        seen.add(key)

        # Create rotation matrices
        rot_z = RotateAxisAngle(angle_z, axis='Z', degrees=True).get_matrix()[0, :3, :3]
        rot_x = RotateAxisAngle(angle_x, axis='X', degrees=True).get_matrix()[0, :3, :3]
        rot_y = RotateAxisAngle(angle_y, axis='Y', degrees=True).get_matrix()[0, :3, :3]

        # Combine the rotations
        rotation = rot_z @ rot_x @ rot_y
        rotations.append(rotation)

    return rotations

def glob2rel(motion_rh, motion_obj, R, root_offset, rel_trans=None):

    fpose_sbj_rotmat = axis_angle_to_matrix(motion_rh['fullpose'])
    global_orient_sbj_rel = rotmul(R, fpose_sbj_rotmat[:, 0])
    fpose_sbj_rotmat[:, 0] = global_orient_sbj_rel

    trans_sbj_rel = rotate((motion_rh['transl'] + root_offset), R) - root_offset
    trans_obj_rel = rotate(motion_obj['transl'], R)

    global_orient_obj_rotmat = axis_angle_to_matrix(motion_obj['global_orient'])
    global_orient_obj_rel = rotmul(global_orient_obj_rotmat, R.transpose(1, 2))

    if rel_trans is None:
        rel_trans = trans_sbj_rel.clone()
        rel_trans[:,1] -= rel_trans[:,1]

    motion_rh['transl'] = trans_sbj_rel
    motion_rh['global_orient'] = matrix_to_axis_angle(global_orient_sbj_rel.squeeze()).squeeze()
    motion_rh['global_orient_rotmat'] = global_orient_sbj_rel
    
    motion_obj['transl'] = trans_obj_rel
    motion_obj['global_orient'] = matrix_to_axis_angle(global_orient_obj_rel.squeeze()).squeeze()
    motion_obj['global_orient_rotmat'] = global_orient_obj_rel

    return motion_rh, motion_obj, rel_trans

def euler(rots, order='xyz', units='deg'):

    rots = np.asarray(rots)
    single_val = False if len(rots.shape)>1 else True
    rots = rots.reshape(-1,3)
    rotmats = []

    for xyz in rots:
        if units == 'deg':
            xyz = np.radians(xyz)
        r = np.eye(3)
        for theta, axis in zip(xyz,order):
            c = np.cos(theta)
            s = np.sin(theta)
            if axis=='x':
                r = np.dot(np.array([[1,0,0],[0,c,-s],[0,s,c]]), r)
            if axis=='y':
                r = np.dot(np.array([[c,0,s],[0,1,0],[-s,0,c]]), r)
            if axis=='z':
                r = np.dot(np.array([[c,-s,0],[s,c,0],[0,0,1]]), r)
        rotmats.append(r)
    rotmats = np.stack(rotmats).astype(np.float32)
    if single_val:
        return rotmats[0]
    else:
        return rotmats



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Preprocess data')

    parser.add_argument('-i', "--input-path", type=Path)
    parser.add_argument('-o', "--output-path", type=Path)
    parser.add_argument('-c', "--config", type=Path, default="./project_config.toml")
    parser.add_argument('-d', "--downsample", type=str, choices=["None", "30fps", "10fps"],
                        default=None, help="Perform downsampling of sequences.")
    parser.add_argument('-s', "--subjects", nargs="+", type=str, default=None,
                        help="Preprocess only selected subjects")
    parser.add_argument('-g', "--generate-keypoints", action="store_true", help="Generate keypoints for objects.")
    parser.add_argument('-m', '--mode', type=str, default="train", choices=["train", "test"], help="Mode of operation: 'train' or 'test'")

    args = parser.parse_args()

    project_config = dict(tomlkit.parse(args.config.read_text()))

    # preset directories
    if project_config["preprocess_grab"]["use_decimated_obj_meshes"]:
        project_config["grab_objects_path"] = args.input_path / "tools/object_meshes/decimated_meshes"
    else:
        project_config["grab_objects_path"] = args.input_path / "tools/object_meshes/contact_meshes"
    # additional parameters
    project_config["input_path"] = args.input_path
    project_config["output_path"] = args.output_path
    if args.downsample is not None:
        project_config["preprocess_grab"]["downsample"] = args.downsample
    if args.subjects is not None:
        project_config["preprocess_grab"]["subjects"] = args.subjects
    
    project_config["mode"] = args.mode
    print("Output path: ", args.output_path)

    config = SimpleNamespace(**project_config)
    preprocess(config)

    if not isinstance(config.grab_objects_path, Path):
        print("NOT PATH")
        config.grab_objects_path = Path(config.grab_objects_path)

    
