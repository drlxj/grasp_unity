import numpy as np
import torch
import trimesh



def trimesh_load(path):
    return trimesh.load(str(path), process=False, validate=False, inspect=False)


def params_to_torch(params, dtype=torch.float32):
    return {k: torch.from_numpy(v).type(dtype) for k, v in params.items()}


def tensor_to_cpu(tensor):
    return tensor.detach().cpu().numpy()


def filter_rh_contact_frames(seq_data):

    table_height = seq_data['object']['params']['transl'][0, 2]
    table_xy = seq_data['object']['params']['transl'][0, :2]
    obj_height = seq_data['object']['params']['transl'][:, 2]
    obj_xy = seq_data['object']['params']['transl'][:, :2]

    contact_array = seq_data['contact']['object']
    # fil1 = (contact_array>0).any(axis=1)
    fil2 = np.logical_or((obj_height>table_height+ .005), (obj_height<table_height- .005))
    fil21 = np.logical_and((obj_height>table_height - .15), (obj_height<table_height + .15))

    fil22 = np.sqrt(np.power(obj_xy-table_xy, 2).sum(-1)) < 0.10

    include_joints = list(range(41, 53))
    exclude_joints = list(range(26, 41))
    include_fil = np.isin(contact_array, include_joints).any(axis=1)
    exclude_fil = ~np.isin(contact_array, exclude_joints).any(axis=1)
    fil3 = np.logical_and(include_fil, exclude_fil)
    # fil4 = np.isin(contact_array, cfg.required_joints).any(axis=1)
    in_contact_frames = fil2*fil21*fil22*fil3

    return in_contact_frames


def prepare_params(params, frame_mask, dtype = np.float32):
    return {k: v[frame_mask].astype(dtype) for k, v in params.items()}


def parse_npz(npz, allow_pickle=True):
    npz = np.load(npz, allow_pickle=allow_pickle)
    npz = {k: npz[k].item() for k in npz.files}
    return npz

def combine_keypoint_pos(joint_pos_local, tip_pos_local):
    """
    input:
    joint_pos_local: (N, 16, 3) tensor, including the wrist (which is [0, 0, 0])
                    (wrist -> index -> middle -> pinky --> ring --> thumb)
    tip_pos_local: (N, 3, 3) tensor, order of (thumb, index, middle, ring, pinky)
    """
    length = joint_pos_local.shape[0]
    combined_key_pos = torch.zeros((length, 20, 3))
    joint_pos_map = [4, 5, 6, 8, 9, 10, 16, 17, 18, 12, 13, 14, 0, 1, 2]
    tip_pos_map = [3, 7, 11, 15, 19]
    combined_key_pos[:, joint_pos_map, :] = joint_pos_local[:, 1:, :]
    combined_key_pos[:, tip_pos_map, :] = tip_pos_local
    return combined_key_pos
    

def estimate_transform(vertices_from, vertices_to):
    """
    Based on compute_similarity_transform from https://github.com/akanazawa/hmr/blob/master/src/benchmark/eval_util.py
    """
    R, t = None, None

    centoid_from = vertices_from.mean(0, keepdims=True)
    centoid_to = vertices_to.mean(0, keepdims=True)

    vertices_from_shifted = vertices_from - centoid_from
    vertices_to_shifted = vertices_to - centoid_to

    vertices_from_shifted = vertices_from_shifted.swapaxes(0, 1)
    vertices_to_shifted = vertices_to_shifted.swapaxes(0, 1)

    H = vertices_from_shifted @ vertices_to_shifted.T

    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # special reflection case
    if np.linalg.det(R) < 0:
        # print("det(R) < R, reflection detected!, correcting for it ...")
        Vt[2, :] *= -1
        R = Vt.T @ U.T

    t = (centoid_to.reshape(3, 1) - R @ centoid_from.reshape(3, 1)).reshape(1, 3)

    return R, t


def get_sequences_list(dataset, input_path, subjects=None, objects=None):
    all_seqs = []
    subjects = ["*"] if subjects is None else subjects
    if dataset == "grab":
        if objects is not None and len(objects) > 0:
            for sbj in subjects:
                for obj in objects:
                    all_seqs.extend(list(input_path.glob(f'grab/{sbj}/{obj}_*.npz')))
        else:
            for sbj in subjects:
                all_seqs.extend(list(input_path.glob(f'grab/{sbj}/*.npz')))
    elif dataset == "behave":
        # sequences / Date<:02d>_Sub<:02d>_<object>_<optional:action> / t<:04d>.000 /
        if objects is not None and len(objects) > 0:
            for sbj in subjects:
                for object in objects:
                    all_seqs.extend(list(input_path.glob(f'*_{sbj}_{object}*/')))
        else:
            for sbj in subjects:
                all_seqs.extend(list(input_path.glob(f'*_{sbj}_*/')))
    elif dataset == "custom":
        if objects is not None and len(objects) > 0:
            for object in objects:
                all_seqs.extend(list(input_path.glob(f'imus_smpl/*/{object}_*/')))
        else:
            all_seqs = list(input_path.glob('imus_smpl/*/*/'))

    return all_seqs
        
def rotate(points,R):
    shape = list(points.shape)
    points = to_tensor(points)
    R = to_tensor(R)
    if len(shape)>3:
        points = points.squeeze()
    if len(shape)<3:
        points = points.unsqueeze(dim=1)
    if R.shape[0] > shape[0]:
        shape[0] = R.shape[0]
    r_points = torch.matmul(points, R.transpose(1,2))
    return r_points.reshape(shape)

def rotmul(rotmat,R):

    if rotmat.ndim>3:
        rotmat = rotmat.squeeze()
    if R.ndim>3:
        R = R.squeeze()
    rot = torch.matmul(rotmat, R)
    return rot