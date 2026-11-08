# Copyright (c) Facebook, Inc. and its affiliates.
# Code by Samarth Brahmbhatt
from pathlib import Path
from matplotlib import pyplot as plt
import trimesh
from import_open3d import *
from open3d import pipelines
import misc as mutils
assert(mutils.load_mano_model is not None)

import numpy as np
import chumpy as ch
import os
import json
import transforms3d.quaternions as txq
import pickle

osp = os.path
o3dr = pipelines.registration


def mano_param_dict(n_pose_params, n_betas=10):
  out = {
    'pose': [0.0 for _ in range(n_pose_params+3)],
    'betas': [0.0 for _ in range(n_betas)],
    'valid': False,
    'mTc': {
      'translation': [0.0, 0.0, 0.0],
      'rotation': [1.0, 0.0, 0.0, 0.0],
    }
  }
  return out


def get_palm_joints(p, n_joints_per_finger=4):
  """
  get the 6 palm joints (root + base of all 5 fingers)
  """
  idx = [0]
  for fidx in range(5):
    idx.append(1 + fidx*n_joints_per_finger)
  return p[idx]


def register_pcs(src, tgt, verbose=True):
  """
  registers two pointclouds by rigid transformation
  target_x = target_T_source * source_x
  """
  assert(len(src) == len(tgt))
  ps = o3dg.PointCloud()
  ps.points = o3du.Vector3dVector(src)
  pt = o3dg.PointCloud()
  pt.points = o3du.Vector3dVector(tgt)
  c = [[i, i] for i in range(len(src))]
  c = o3du.Vector2iVector(c)
  r = o3dr.TransformationEstimationPointToPoint()
  r.with_scaling = False
  if verbose:
    print('Rigid registration RMSE (before) = {:f}'.
          format(r.compute_rmse(ps, pt, c)))
  tTs = r.compute_transformation(ps, pt, c)
  pst = ps.transform(tTs)
  if verbose:
    print('Rigid registration RMSE (after) = {:f}'.
          format(r.compute_rmse(pst, pt, c)))
  return tTs


class MANOFitter(object):
  _mano_dicts = None
  
  def __init__(self):
    if MANOFitter._mano_dicts is None:
      MANOFitter._mano_dicts = []
      for hand_name in ['RIGHT']:
        filename = osp.join('/work/luox4/grab/smplx_models/mano/',
                            'MANO_{:s}.pkl'.format(hand_name))
        with open(filename, 'rb') as f:
          MANOFitter._mano_dicts.append(pickle.load(f, encoding='latin1'))

  @staticmethod 
  def fit_joints(both_joints, n_pose_params=15, shape_sigma=10.0,
                save_filename=None):
    """
    Fits the MANO model to hand joint 3D locations
    both_jonts: tuple of length 2, 21 joints per hand, e.g. output of ContactPose.hand_joints()
    n_pose_params: number of pose parameters (excluding 3 global rotation params)
    shape_sigma: reciprocal of shape regularization strength
    save_filename: file where the fitting output will be saved in JSON format
    """
    mano_params = []
    for hand_idx, joints in enumerate(both_joints):
      if joints is None:  # hand is not present
        mano_params.append(mano_param_dict(n_pose_params))  # dummy
        continue
      cp_joints = mutils.openpose2mano(joints)

      # MANO model
      m = mutils.load_mano_model(MANOFitter._mano_dicts[hand_idx],
                                 ncomps=n_pose_params, flat_hand_mean=False)
      m.betas[:] = np.zeros(m.betas.size)
      m.pose[:]  = np.zeros(m.pose.size)
      mano_joints = mutils.mano_joints_with_fingertips(m)
      mano_joints_np = np.array([[float(mm) for mm in m] for m in mano_joints])

      # align palm
      cp_palm = get_palm_joints(np.asarray(cp_joints))
      mano_palm = get_palm_joints(np.asarray(mano_joints_np))
      mTc = register_pcs(cp_palm, mano_palm)
      cp_joints = np.dot(mTc, np.vstack((cp_joints.T, np.ones(len(cp_joints)))))
      cp_joints = cp_joints[:3].T
      cp_joints = ch.array(cp_joints)

      # set up objective
      objective = [m-c for m,c in zip(mano_joints, cp_joints)]
      mean_betas = ch.array(np.zeros(m.betas.size))
      objective.append((m.betas - mean_betas) / shape_sigma)
      # optimize
      ch.minimize(objective, x0=(m.pose, m.betas, m.trans), method='dogleg')

      p = mano_param_dict(n_pose_params)
      p['pose']  = np.array(m.pose).tolist()
      p['betas'] = np.array(m.betas).tolist()
      p['valid'] = True
      p['mTc']['translation'] = (mTc[:3, 3] - np.array(m.trans)).tolist()
      p['mTc']['rotation'] = txq.mat2quat(mTc[:3, :3]).tolist()
      mano_params.append(p)

      # to access hand mesh vertices and faces
      vertices = np.array(m.r)
      vertices = mutils.tform_points(np.linalg.inv(mTc), vertices)
      faces = np.array(m.f)

    if save_filename is not None:
      with open(save_filename, 'w') as f:
        json.dump(mano_params, f, indent=4, separators=(',', ':'))
      print('{:s} written'.format(save_filename))
    return {
        "mano_params": mano_params,
        "vertices": vertices,
        "faces": faces
    }

  

if __name__ == "__main__":
  import json
  paths = json.load(open("./paths.json", "r"))


  data_folder = Path("/work/luox4/object_popup_data/unity_data_collection/unity_data_collection_20250601")
  sub_ids = ["s3", "s4", "s5"]

  # Instantiate fitter
  fitter = MANOFitter()

  in_reach_global_orientation = []
  out_of_reach_global_orientation = []
  in_reach_joint_rotation = []
  out_of_reach_joint_rotation = []
  for sub_id in sub_ids:
      data_folder_sub = data_folder / sub_id
      npz_files = list(data_folder_sub.rglob("**/features.npz"))
      for npz_file in npz_files:
          print(f"Processing {npz_file}")
          data = np.load(npz_file, allow_pickle=True)
          out_of_reach_joints_3d = data["subject_joints_pos_rel2wrist"]
          in_reach_joints_3d = data["in_reach_subject_joints_pos_rel2wrist"]
          object_pcl = data["object_pointcloud"]
          object_translation = data["object_translation"]

          # Fit the model
          in_reach_result = fitter.fit_joints(np.expand_dims(in_reach_joints_3d, axis=0), n_pose_params=45)
          out_of_reach_result = fitter.fit_joints(np.expand_dims(out_of_reach_joints_3d, axis=0), n_pose_params=45)

          in_reach_pose = np.array(in_reach_result["mano_params"][0]["pose"])
          out_of_reach_pose = np.array(out_of_reach_result["mano_params"][0]["pose"])

          in_reach_global_orientation.append(in_reach_pose[:3])
          out_of_reach_global_orientation.append(out_of_reach_pose[:3])
          in_reach_joint_rotation.append(in_reach_pose[3:])
          out_of_reach_joint_rotation.append(out_of_reach_pose[3:])

          # Save the results
          output_file = npz_file.parent / "mano_fitting_results.npz"
          np.savez(output_file, 
                   in_reach_mano_params=in_reach_result["mano_params"][0],
                   out_of_reach_mano_params=out_of_reach_result["mano_params"][0],
                   in_reach_vertices=in_reach_result["vertices"],
                   in_reach_faces=in_reach_result["faces"],
                   out_of_reach_vertices=out_of_reach_result["vertices"],
                   out_of_reach_faces=out_of_reach_result["faces"])

          # vertices = in_reach_result["vertices"]
          # faces = in_reach_result["faces"]

          # hand_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
          # joint_pcl = trimesh.PointCloud(in_reach_joints_3d)
          # object_pcl = trimesh.PointCloud(object_pcl + object_translation)
          # scene = trimesh.Scene([hand_mesh, object_pcl, joint_pcl])
          # scene.show()
  # # Create a bar chart for distance distribution
  # plt.figure(figsize=(10, 6))
  # plt.hist(joint_distances, bins=20, color='blue', alpha=0.7)
  # plt.xlabel("Distance")
  # plt.ylabel("Frequency")
  # plt.title("Hand Joint Distance Distribution")
  # plt.grid(True)
  # plt.tight_layout()
  # plt.savefig("hand_joint_distance_distribution.png", dpi=300)
  # plt.show()
  # Combine global orientations and poses into arrays
  in_reach_global_orientation = np.array(in_reach_global_orientation)  # Shape: (N, 3)
  out_of_reach_global_orientation = np.array(out_of_reach_global_orientation)  # Shape: (N, 3)
  in_reach_joint_rotation = np.array(in_reach_joint_rotation)  # Shape: (N, P)
  out_of_reach_joint_rotation = np.array(out_of_reach_joint_rotation)  # Shape: (N, P)

  # Create labels for visualization
  labels = np.concatenate([
      np.zeros(len(in_reach_global_orientation)),  # Label 0 for in-reach
      np.ones(len(out_of_reach_global_orientation))  # Label 1 for out-of-reach
  ])

  # Combine data for t-SNE
  global_orientation_data = np.concatenate([in_reach_global_orientation, out_of_reach_global_orientation], axis=0)
  pose_data = np.concatenate([in_reach_joint_rotation, out_of_reach_joint_rotation], axis=0)

  # Apply t-SNE to global orientations
  from sklearn.manifold import TSNE
  tsne_global = TSNE(n_components=2, perplexity=30, random_state=0)
  global_orientation_embeddings = tsne_global.fit_transform(global_orientation_data)

  # Apply t-SNE to poses
  tsne_pose = TSNE(n_components=2, perplexity=30, random_state=0)
  pose_embeddings = tsne_pose.fit_transform(pose_data)

  # Plot t-SNE results for global orientations
  plt.figure(figsize=(10, 6))
  plt.scatter(global_orientation_embeddings[labels == 0, 0], global_orientation_embeddings[labels == 0, 1], c='blue', label='In Reach', alpha=0.7)
  plt.scatter(global_orientation_embeddings[labels == 1, 0], global_orientation_embeddings[labels == 1, 1], c='red', label='Out of Reach', alpha=0.7)
  plt.title("t-SNE Visualization of Global Orientations")
  plt.xlabel("Component 1")
  plt.ylabel("Component 2")
  plt.legend()
  plt.grid(True)
  plt.tight_layout()
  plt.savefig("tsne_global_orientation.png", dpi=300)
  plt.show()

  # Plot t-SNE results for poses
  plt.figure(figsize=(10, 6))
  plt.scatter(pose_embeddings[labels == 0, 0], pose_embeddings[labels == 0, 1], c='blue', label='In Reach', alpha=0.7)
  plt.scatter(pose_embeddings[labels == 1, 0], pose_embeddings[labels == 1, 1], c='red', label='Out of Reach', alpha=0.7)
  plt.title("t-SNE Visualization of Poses")
  plt.xlabel("Component 1")
  plt.ylabel("Component 2")
  plt.legend()
  plt.grid(True)
  plt.tight_layout()
  plt.savefig("tsne_pose.png", dpi=300)
  plt.show()



  