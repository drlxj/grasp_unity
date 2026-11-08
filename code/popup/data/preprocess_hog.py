import argparse
import gc
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import tomlkit
from tqdm import tqdm
from .HOG_dataloader import HOGDataset
import torch
from torch.utils.data import DataLoader
from data_config import hog_cfg
from popup.utils.manopth.manopth.manolayer import ManoLayer
from pytorch3d.io import load_obj
from pytorch3d.structures import Meshes
from pytorch3d.ops import sample_points_from_meshes
from pytorch3d.transforms import matrix_to_rotation_6d, axis_angle_to_matrix, RotateAxisAngle
import trimesh
from bps_torch.bps import bps_torch
from ..utils.preprocess import tensor_to_cpu

import os
os.environ["DISPLAY"] = ":10.0" # set the display to the server's display

def write_mtllib_reference(obj_path, mtl_filename):
    with open(obj_path, "r") as f:
        lines = f.readlines()
    if not any(line.startswith("mtllib") for line in lines):
        lines.insert(0, f"mtllib {mtl_filename}\n")
        with open(obj_path, "w") as f:
            f.writelines(lines)

def copy_textures_from_mtl(mtl_path, source_dir, dest_dir):
    with open(mtl_path, "r") as f:
        for line in f:
            if line.startswith("map_Kd") or line.startswith("map_Bump") or line.startswith("bump"):
                tex_filename = line.strip().split()[-1]
                src_tex = source_dir / tex_filename
                dst_tex = dest_dir / tex_filename
                if src_tex.exists():
                    shutil.copy(src_tex, dst_tex)
                else:
                    print(f"⚠ Warning: Texture file '{tex_filename}' not found in {source_dir}.")

def preprocess_object_meshes(model_path, output_path, device='cpu'):
    obj_templates = {
        "verts_h": {},
        "faces": {},
        "obj_midpoint": {}
    }

    obj_list = list(model_path.iterdir())
    print("loading object meshes ...")

    for obj_path in obj_list:
        obj_name = obj_path.name
        obj_mesh_path = obj_path / f"{obj_name}.obj"
        obj_mtl_path = obj_path / f"{obj_name}.mtl"
        obj_idx = int(obj_name.split('_')[0])
        obj_scale = hog_cfg._OBJECT_SCALE_FIXED[obj_idx - 1]

        # Load with PyTorch3D (for templates)
        obj_verts, obj_faces, _ = load_obj(obj_mesh_path, load_textures=True)

        obj_verts_template = obj_verts * float(obj_scale) / 100
        obj_faces_template = obj_faces.verts_idx
        obj_midpoint = compute_mesh_center(vertices=obj_verts_template, faces=obj_faces_template)
        obj_verts_template -= obj_midpoint

        # Save transformed .obj via trimesh
        preprocess_object_mesh = trimesh.load(obj_mesh_path, force='mesh')
        preprocess_object_mesh.apply_scale(float(obj_scale) / 100)
        preprocess_object_mesh.apply_translation(-obj_midpoint.cpu())

        output_sub_path = output_path / f"{obj_name}_preprocessed"
        output_sub_path.mkdir(parents=True, exist_ok=True)
        output_obj_path = output_sub_path / f"{obj_name}.obj"
        output_mtl_path = output_sub_path / f"{obj_name}.mtl"

        preprocess_object_mesh.export(output_obj_path)

        # Copy original .mtl
        if obj_mtl_path.exists():
            shutil.copy(obj_mtl_path, output_mtl_path)

            # Copy textures referenced in the .mtl file
            copy_textures_from_mtl(obj_mtl_path, source_dir=obj_path, dest_dir=output_sub_path)

            # Ensure obj file references the .mtl
            write_mtllib_reference(output_obj_path, f"{obj_name}.mtl")
        else:
            print(f"⚠ Warning: No .mtl file found for {obj_name}")

        # Store tensors for later use
        obj_verts_template = obj_verts_template.to(device)
        h = torch.ones((obj_verts_template.shape[0], 1), device=device)
        obj_verts_template_h = torch.cat((obj_verts_template, h), 1)
        obj_faces_template = obj_faces_template.to(device)
        obj_midpoint = obj_midpoint.to(device)

        obj_templates["verts_h"][obj_idx] = obj_verts_template_h
        obj_templates["faces"][obj_idx] = obj_faces_template
        obj_templates["obj_midpoint"][obj_idx] = obj_midpoint

    print("... done")
    return obj_templates

# def preprocess_object_meshes(model_path, output_path, device='cpu'):
#     obj_templates = {}
#     obj_templates["verts_h"] = {}
#     obj_templates["faces"] = {}
#     obj_templates["obj_midpoint"] = {}

#     obj_list = list(model_path.iterdir())

#     print("loading object meshes ...")
#     for obj_path in obj_list:
#         obj_name = obj_path.name
#         obj_mesh_path = obj_path / f"{obj_name}.obj"
#         obj_idx = int(obj_name.split('_')[0])
#         obj_scale = hog_cfg._OBJECT_SCALE_FIXED[obj_idx-1]

#         obj_verts, obj_faces, _ = load_obj(obj_mesh_path)

#         obj_verts_template = obj_verts * float(obj_scale) / 100
#         obj_faces_template = obj_faces.verts_idx
#         # obj_faces_template = torch.unsqueeze(obj_faces.verts_idx, axis=0)
#         obj_midpoint = compute_mesh_center(vertices=obj_verts_template, faces=obj_faces_template)
#         obj_verts_template -= obj_midpoint

#         preprocess_object_mesh = trimesh.load(obj_mesh_path)
#         preprocess_object_mesh.apply_scale(float(obj_scale) / 100)
#         preprocess_object_mesh.apply_translation(-obj_midpoint.cpu())
#         preprocess_object_mesh.export(output_path / f"{obj_name}.ply")

#         obj_verts_template = obj_verts_template.to(device)
#         h = torch.ones((obj_verts_template.shape[0], 1), device=device)
#         obj_verts_template_h = torch.cat((obj_verts_template, h), 1)
#         obj_faces_template = obj_faces_template.to(device)
#         obj_midpoint = obj_midpoint.to(device)

#         obj_templates["verts_h"][obj_idx] = obj_verts_template_h
#         obj_templates["faces"][obj_idx] = obj_faces_template
#         obj_templates["obj_midpoint"][obj_idx] = obj_midpoint
#     print("... done")

#     return obj_templates

def compute_mesh_center(vertices: torch.Tensor, faces: torch.Tensor):
    v1 = vertices[faces[:, 0]]  # Shape: (M, 3)
    v2 = vertices[faces[:, 1]]  # Shape: (M, 3)
    v3 = vertices[faces[:, 2]]  # Shape: (M, 3)

    triangle_centroids = (v1 + v2 + v3) / 3  # Shape: (M, 3)

    cross_product = torch.cross(v2 - v1, v3 - v1, dim=1)  # Shape: (M, 3)
    triangle_areas = torch.norm(cross_product, dim=1) / 2  # Shape: (M,)

    weighted_centroids = triangle_centroids * triangle_areas[:, None] # Shape: (M, 3)

    total_weighted_centroid = torch.sum(weighted_centroids, dim=0)  # Shape: (3,)
    total_area = torch.sum(triangle_areas)  # Scalar

    center = total_weighted_centroid / total_area  # Shape: (3,)
    return center

def generate_random_rotation():
    # Define angle ranges for each axis
    angle_range_z = (-60, 60)  # degrees
    angle_range_x = (-10, 10)  # degrees
    angle_range_y = (-10, 10)  # degrees
    
    # Generate random angles within the specified ranges
    angle_z = torch.FloatTensor(1).uniform_(*angle_range_z).item()
    angle_x = torch.FloatTensor(1).uniform_(*angle_range_x).item()
    angle_y = torch.FloatTensor(1).uniform_(*angle_range_y).item()
    
    # Create rotation matrices for each axis
    rot_z = RotateAxisAngle(angle_z, axis='Z', degrees=True).get_matrix()[0, :3, :3]
    rot_x = RotateAxisAngle(angle_x, axis='X', degrees=True).get_matrix()[0, :3, :3]
    rot_y = RotateAxisAngle(angle_y, axis='Y', degrees=True).get_matrix()[0, :3, :3]
    
    # Combine the rotation matrices
    # The order of multiplication determines the order of rotations.
    # Here, we apply Z rotation first, then X, then Y.
    rotation = rot_z @ rot_x @ rot_y
    
    return rotation

def process_object_meshes(sample, obj_templates, device):
    obj_ids = [int(s) for s in sample['obj_ids']]
    obj_verts_template_h = [obj_templates["verts_h"][obj_id].to(device) for obj_id in obj_ids]  # List of (N_i, 4)
    obj_faces_template = [obj_templates["faces"][obj_id].to(device) for obj_id in obj_ids]  # List of (M_i, 3)
    obj_midpoint = [obj_templates["obj_midpoint"][obj_id].to(device) for obj_id in obj_ids]  # List of (3,)

    obj_mat = sample['object_mat'].to(device)  # (num_objects, 4, 4)
    obj_mat[:, :3, 3] /= 100  # Normalize translation

    translation_camera_list = []
    T_world2center_list = []
    obj_rot_mat_list = []
    obj_mesh_list = []

    for i in range(len(obj_verts_template_h)):  
        verts = obj_verts_template_h[i]  # (N_i, 4)
        faces = obj_faces_template[i]  # (M_i, 3)
        midpoint = obj_midpoint[i]  # (3,)

        mat = obj_mat[i]  # (4, 4)

        # Transform object vertices to world coordinates
        obj_points = torch.mm(verts, mat.T)  # (N_i, 4)
        obj_verts_world = obj_points[:, :3] / obj_points[:, 3:]  # (N_i, 3)

        # Remove translation (keep only rotation)
        obj_rot_mat = mat.clone()
        obj_rot_mat[:3, 3] = 0  # Set translation to 0
        obj_points_wo_transl = torch.mm(verts, obj_rot_mat.T)  # (N_i, 4)
        obj_full_verts_wo_transl = obj_points_wo_transl[:, :3] / obj_points_wo_transl[:, 3:]  # (N_i, 3)

        # Compute translation between camera and object
        translation_camera = (obj_verts_world - obj_full_verts_wo_transl)[0]  # Take first vertex, shape (3,)
        T_world2center = -torch.mm(obj_rot_mat[:3, :3], midpoint.unsqueeze(1)).squeeze()  # Shape: (3,)

        translation_camera_list.append(translation_camera)
        T_world2center_list.append(T_world2center)
        obj_rot_mat_list.append(obj_rot_mat[:3, :3])  # Store rotation matrix

        # Accumulate Mesh objects for batch processing
        obj_mesh_list.append(Meshes(verts=[obj_full_verts_wo_transl], faces=[faces]))

    # Convert lists to batched tensors
    translation_camera = torch.stack(translation_camera_list).to(device)  # (num_objects, 3)
    T_world2center = torch.stack(T_world2center_list).to(device)  # (num_objects, 3)
    obj_rot_mats = torch.stack(obj_rot_mat_list).to(device)  # (num_objects, 3, 3)

    # Create batched PyTorch3D Mesh object
    obj_meshes = Meshes(
        verts=[m.verts_list()[0] for m in obj_mesh_list], 
        faces=[m.faces_list()[0] for m in obj_mesh_list]
    ).to(device)

    return translation_camera, T_world2center, obj_rot_mats, obj_meshes

def preprocess(cfg):
    setup = 's0'
    split = 'all'

    bps_fname = Path("data/bps_new.npz")
    bps_basis = torch.from_numpy(np.load(bps_fname)['basis']).to(torch.float32)
    bps = bps_torch(bps_type="custom", custom_basis=bps_basis)

    batch_size = 64
    HOG = HOGDataset(setup, split, db_path=cfg.input_path)
    HOG_loader = DataLoader(HOG, batch_size=batch_size, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mano_layer = ManoLayer(side='right', mano_root=hog_cfg.mano_path, use_pca=False, flat_hand_mean=True,
                                center_idx=0, ncomps=45, root_rot_mode="axisang", joint_rot_mode="axisang").to(device)
    hand_faces_template = mano_layer.th_faces.repeat(1, 1, 1)
    
    print(f"Save in {cfg.output_path}")
    obj_model_path = cfg.input_path / "obj_scanned_models"
    preprocess_obj_save_path = cfg.output_path / "object_meshes_hog_scaled"
    preprocess_obj_save_path.mkdir(parents=True, exist_ok=True)
    obj_templates = preprocess_object_meshes(model_path=obj_model_path, output_path=preprocess_obj_save_path, device=device)
    
    for idx, sample in tqdm(enumerate(HOG_loader), total=len(HOG_loader)):
        
        frame = sample['frame']
        rgb_path = sample['rgb_path']

        translation_camera, T_world2center, obj_rot_mat, obj_meshes = process_object_meshes(sample, obj_templates, device)

        ## set hand parameters
        hand_mano_rot = sample['mano_trans'].to(device)
        hand_mano_pose = sample['mano_pose'].to(device)
        hand_mano_shape = sample['mano_betas'].to(device)

        mano_param = torch.cat([hand_mano_rot, hand_mano_pose], dim=1).to(device)
        rh_verts, rh_joints = mano_layer(mano_param, hand_mano_shape)

        hand_scale = sample['hand_scale'].to(device)
        hand_xyz_root = sample['hand_xyz_root'].to(device)

        rh_verts  = ((rh_verts / hand_scale.view(-1, 1, 1)) + hand_xyz_root.view(-1, 1, 3)) / 100 + T_world2center.view(-1, 1, 3)
        rh_joints = ((rh_joints / hand_scale.view(-1, 1, 1)) + hand_xyz_root.view(-1, 1, 3)) / 100 + T_world2center.view(-1, 1, 3)

        # # Create trimesh objects
        # i = 10
        # mano_verts_np = (rh_verts - rh_verts[:, 0:1]).cpu().detach().numpy()  # Shape: [N, 3] verts_cam.squeeze(0) - verts_cam[0, 0:1]
        # hand_faces_np = hand_faces_template[0].cpu().detach().numpy()  # Shape: [F, 3]
        # obj_verts_np = (obj_full_verts_wo_transl - rh_verts[:, 0:1] + translation_camera).cpu().detach().numpy()   # Shape: [N, 3]
        # obj_faces_np = obj_faces_template[i].cpu().detach().numpy()  # Shape: [F, 3]
        # hand_mesh = trimesh.Trimesh(vertices=mano_verts_np[i], faces=hand_faces_np, process=False)
        # object_mesh = trimesh.Trimesh(vertices=obj_verts_np[i], faces=obj_faces_np, process=False)

        # # Visualize the hand and object meshes
        # scene = trimesh.Scene([hand_mesh, object_mesh])
        # scene.show()

        rotation_matrices = [torch.eye(3).to(device)] 
        if cfg.is_augmentation:
            n_rotation = cfg.n_rotation
            for _ in range(n_rotation - 1):
                rotation_matrices.append(generate_random_rotation().to(device))

        # ============ 1 extract features for subject
        # ===== 1.1 hand rotation
        for rot_i in range(len(rotation_matrices)):
            rh_glb_orient_aa = hand_mano_rot.clone()
            rh_glb_orient_mat = axis_angle_to_matrix(rh_glb_orient_aa)
            rh_glb_orient_mat_rotated = torch.einsum("ij,tjk->tik", rotation_matrices[rot_i], rh_glb_orient_mat)
            rh_glb_orient_6d = matrix_to_rotation_6d(rh_glb_orient_mat_rotated)

            # ===== 1.2 hand position
            rh_joints = rh_joints.to(dtype=torch.float32)
            rh_verts = rh_verts.to(dtype=torch.float32)
            rh_joints_rel2wrist_rotated = torch.einsum("ij,bkj->bki", rotation_matrices[rot_i], rh_joints- rh_joints[:, 0:1])
            rh_verts_rel2wrist_rotated = torch.einsum("ij,bkj->bki", rotation_matrices[rot_i], rh_verts - rh_joints[:, 0:1])
            hand_bps_20 = bps.encode(rh_joints_rel2wrist_rotated[:, 1:], feature_type=["dists"])["dists"].cpu()
            hand_bps_21 = bps.encode(rh_verts_rel2wrist_rotated, feature_type=["dists"])["dists"].cpu()

            # ============ 2 extract features for object
            obj_orient_mat_rotated = torch.einsum("ij,bjk->bik", rotation_matrices[rot_i], obj_rot_mat)
            obj_rot_6d = matrix_to_rotation_6d(obj_orient_mat_rotated)

            # sample points from object mesh
            obj_sampled_points_wo_transl, obj_sampled_normals = sample_points_from_meshes(
                obj_meshes, num_samples=cfg.obj_keypoints_npoints, return_normals=True)
            obj_sampled_points_wo_transl_rotated = torch.einsum("ij,tnj->tni", rotation_matrices[rot_i], obj_sampled_points_wo_transl)
            obj_sampled_normals_rotated = torch.einsum("ij,tnj->tni", rotation_matrices[rot_i], obj_sampled_normals)

            obj_bps_rotated = bps.encode(obj_sampled_points_wo_transl_rotated, feature_type=["dists"])["dists"].cpu()

            obj_rel_translation = (translation_camera.unsqueeze(1) - rh_joints[:, 0:1]).squeeze(1)
            obj_rel_translation = torch.einsum("ij,bj->bi", rotation_matrices[rot_i], obj_rel_translation)

            obj_sampled_points_rotated = obj_sampled_points_wo_transl_rotated + obj_rel_translation.unsqueeze(1)
            obj_bps = bps.encode(obj_sampled_points_rotated, feature_type=["dists"])["dists"].cpu()

            # # ==================================================
            # # Visualize the contact scene
            # i = 10
            # obj_sampled_points_rotated_np = tensor_to_cpu(obj_sampled_points_rotated[i])
            # obj_sampled_vnormals_np = tensor_to_cpu(obj_sampled_normals_rotated[i])

            # obj_pcl_trimesh = trimesh.PointCloud(obj_sampled_points_rotated_np)
            # sbj_joints_trimesh = trimesh.PointCloud(rh_joints_rel2wrist_rotated[i].detach().cpu().numpy())
            # sbj_vertices_trimesh = trimesh.PointCloud(rh_verts_rel2wrist_rotated[i].detach().cpu().numpy())

            # # Create normals as line segments
            # def create_normals_lines(vertices, normals, scale=0.01):
            #     normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
            #     endpoints = vertices + normals * scale
            #     lines = np.hstack([vertices, endpoints]).reshape(-1, 3)
            #     lines = lines.reshape(-1, 2, 3)
            #     return trimesh.load_path(lines)
            
            # obj_normals_lines = create_normals_lines(obj_sampled_points_rotated_np, obj_sampled_vnormals_np)
            # scene = trimesh.Scene([sbj_joints_trimesh, sbj_vertices_trimesh, obj_pcl_trimesh, obj_normals_lines])
            # scene.show()

            # TODO: issue in distances

            # ============ 3 distance features
            all_sbj_joints_pos = rh_joints_rel2wrist_rotated.clone()
            distances = torch.linalg.norm(obj_sampled_points_rotated.unsqueeze(2) - all_sbj_joints_pos.unsqueeze(1), dim=-1)  # Shape: (T, n_verts, n_joints)

            closest_indices = torch.topk(-distances, k=10, dim=1).indices  # Shape: (T, 10, n_joints)
            closest_points = torch.gather(
                obj_sampled_points_rotated.unsqueeze(2).expand(-1, -1, distances.shape[-1], -1),  # Shape: (T, n_verts, n_joints, 3)
                dim=1,
                index=closest_indices.unsqueeze(-1).expand(-1, -1, -1, obj_sampled_points_rotated.shape[-1])  # Shape: (T, 10, n_joints, 3)
            )  # Shape: (T, 10, n_joints, 3)

            # Calculate distance fields (vector from joint to object points)
            distance_fields = (closest_points - all_sbj_joints_pos.unsqueeze(1)).reshape((-1, 21, 10, 3))  # Shape: (T, n_joints, 10, 3)

            # ============ 4 Save data
            for i in range(len(rgb_path)):  # Iterate through each sample in the batch
                seq_name_i = rgb_path[i].split('/')[-5]
                _, seq_subject, _, seq_object_idx, _, seq_grasp_idx = seq_name_i.split('_')
                seq_subject = seq_subject.replace("S", "s")
                object_name = sample['object_name'][i]

                # Construct output path
                output_path = cfg.output_path / f"{seq_subject}" / f"{object_name}_{seq_object_idx}_grasp_{seq_grasp_idx}" / f"t_{frame[i]}"
                output_path.mkdir(parents=True, exist_ok=True)

                # Save .npz file for the current sample
                np.savez(output_path / f"features_{rot_i}.npz",
                        action=seq_grasp_idx,
                        subject=seq_subject,
                        subject_global_rot=tensor_to_cpu(rh_glb_orient_6d[i]),  # [6]
                        subject_joints_pos_rel2wrist=tensor_to_cpu(rh_joints_rel2wrist_rotated[i, 1:]),  # [20, 3]
                        subject_vertices_pos_rel2wrist=tensor_to_cpu(rh_verts_rel2wrist_rotated[i]),  # [778, 3]
                        hand_bps_20=tensor_to_cpu(hand_bps_20[i]),  # [4096]
                        hand_bps_21=tensor_to_cpu(hand_bps_21[i]),  # [4096]
                        object_name=object_name,
                        object_translation=tensor_to_cpu(obj_rel_translation[i]),  # [3]
                        object_orientation=tensor_to_cpu(obj_orient_mat_rotated[i]),  # [3, 3]
                        object_pointcloud=tensor_to_cpu(obj_sampled_points_rotated[i]),  # [1024, 3]
                        object_normals=tensor_to_cpu(obj_sampled_normals_rotated[i]),  # [1024, 3]
                        object_bps=tensor_to_cpu(obj_bps[i]), # [4096]
                        object_bps_wo_transl=tensor_to_cpu(obj_bps_rotated[i]), # [4096]
                        distance_fields=tensor_to_cpu(distance_fields[i]), # (21, 10, 3)
                        )  
                        

        del frame, rgb_path
        gc.collect()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Preprocess data')

    parser.add_argument('-i', "--input-path", type=Path)
    parser.add_argument('-o', "--output-path", type=Path)
    parser.add_argument('-c', "--config", type=Path, default="./project_config.toml")
    parser.add_argument('-s', "--split", type=str, choices=["s0", "s1", "s2", "s3", "s4"])

    args = parser.parse_args()

    project_config = dict(tomlkit.parse(args.config.read_text()))

    # additional parameters
    project_config["input_path"] = args.input_path
    project_config["output_path"] = args.output_path
    project_config["split_mode"] = args.split
    print("Output path: ", args.output_path)

    config = SimpleNamespace(**project_config)
    preprocess(config)