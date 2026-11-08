import numpy as np
import trimesh


COLORS = {
    "thumb": [255, 0, 0, 255],
    "index": [0, 255, 0, 255],
    "middle": [0, 0, 255, 255],
    "ring": [255, 255, 0, 255],
    "pinky": [255, 0, 255, 255],
    "root": [0, 255, 255, 255],
}
JOINT_COLORS = np.array(
    [COLORS["root"]] +
    [COLORS["thumb"]]*4 + [COLORS["index"]]*4 + [COLORS["middle"]]*4 +
    [COLORS["ring"]]*4 + [COLORS["pinky"]]*4
)

def visualize_hand_with_skeleton(hand_pts, joint_colors, scene):
    hand_mesh = trimesh.PointCloud(hand_pts, colors=joint_colors)
    scene.add_geometry(hand_mesh)
    lines = [
        [0, 1], [1, 2], [2, 3], [3, 4],
        [0, 5], [5, 6], [6, 7], [7, 8],
        [0, 9], [9,10], [10,11], [11,12],
        [0,13], [13,14], [14,15], [15,16],
        [0,17], [17,18], [18,19], [19,20],
    ]
    segments = np.array([[hand_pts[s], hand_pts[e]] for s, e in lines])
    path = trimesh.load_path(segments)
    scene.add_geometry(path)

def save_scene_as_image(scene, save_path, width=1000, height=1000):
    """Save the scene as a PNG image file."""
    # Set the scene size
    scene.camera.resolution = (width, height)
    
    # Render the scene to an image
    png = scene.save_image(resolution=(width, height), visible=False)
    
    # Save the image
    with open(save_path, 'wb') as f:
        f.write(png)
        

def visualize_scene(hand_pts, obj_pcl, obj_trans, joint_colors=JOINT_COLORS, hand_rot_matrices=None, save_path=None):
    scene = trimesh.Scene()
    visualize_hand_with_skeleton(hand_pts, joint_colors, scene)
    # if hand_rot_matrices is not None:
    #     visualize_joint_orientations(hand_pts, hand_rot_matrices, scene)
    obj_mesh = trimesh.PointCloud(obj_pcl + obj_trans, colors=np.tile([255, 0, 0, 255], (obj_pcl.shape[0], 1)))
    scene.add_geometry(obj_mesh)
    add_coordinate_frame(scene)
    set_camera(scene)

    # Always save PNG if save_path is provided
    if save_path is not None:
        save_scene_as_image(scene, save_path)
    

def make_camera_look_at(eye, target=np.zeros(3), up=np.array([0, 1, 0])):
    eye = np.asarray(eye)
    target = np.asarray(target)
    up = np.asarray(up)

    forward = eye - target
    forward /= np.linalg.norm(forward)

    right = np.cross(up, forward)
    right /= np.linalg.norm(right)

    true_up = np.cross(forward, right)

    camera_transform = np.eye(4)
    camera_transform[:3, 0] = right     # X → red → right
    camera_transform[:3, 1] = true_up   # Y → green → up
    camera_transform[:3, 2] = forward   # Z → blue → forward
    camera_transform[:3, 3] = eye       # camera position
    return camera_transform

def add_coordinate_frame(scene):
    axis = trimesh.creation.axis(origin_size=0.005, axis_radius=0.002, axis_length=0.1)
    scene.add_geometry(axis)

def set_camera(scene):
    camera_transform = make_camera_look_at(eye=[0.3, 0.3, -1])
    scene.camera_transform = camera_transform