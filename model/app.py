"""Real-time UDP inference server for the DistanceGrasp Unity VR client."""

import argparse
from pathlib import Path
import queue
import numpy as np
import torch

from app.udp import UdpComms
from app.messages import TelemetryMessage, CommandMessage
from app.misc import quaternion_to_matrix
from app.obj_dataset import ObjectDataset
from nets import InferenceNet

_MODEL_DIR = Path(__file__).resolve().parent
_DEFAULT_CKPT = _MODEL_DIR.parent / "checkpoints" / "0026_dual_branch_within_subject" / "epoch_0119.tar"
_DEFAULT_NULL_POSE = _MODEL_DIR / "files" / "hand_joint_position_wo_orientation_1.npz"

# Unity left-handed frame -> Python right-handed frame (mirror X axis)
R_UNITY2PYTHON = torch.tensor([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
T_QUAT_UNITY2PYTHON = torch.eye(4)
T_QUAT_UNITY2PYTHON[1:, 1:] = -R_UNITY2PYTHON


def unity_quat_to_matrix(quat_unity: torch.Tensor) -> torch.Tensor:
    """Convert Unity quaternions (N, 4) in (x, y, z, w) order to right-handed (N, 3, 3) rotation matrices."""
    quat_wxyz = quat_unity[:, [3, 0, 1, 2]]
    quat_python = torch.einsum("ij,nj->ni", T_QUAT_UNITY2PYTHON, quat_wxyz)
    return quaternion_to_matrix(quat_python)


def infer_frame(
    telemetry_packet: TelemetryMessage,
    model: InferenceNet,
    obj_dataset: ObjectDataset,
    null_hand_pose: np.ndarray = None,
    null_threshold: float = 0.05,
    canonical_object: bool = False,
) -> CommandMessage:
    """Run one inference step from a Unity TelemetryMessage and build the CommandMessage reply."""
    obj_types = telemetry_packet.object_types
    object_type_ids = telemetry_packet.object_type_ids
    num_objects = telemetry_packet.object_count

    obj_quats_unity = torch.as_tensor(telemetry_packet.object_orientations, dtype=torch.float32)
    obj_rot_matrices = unity_quat_to_matrix(obj_quats_unity)  # (N, 3, 3)

    # Hand joints: 20 Unity joints relative to wrist -> mirror X -> prepend wrist (0, 0, 0) -> (21, 3)
    hand_joints_unity = torch.as_tensor(telemetry_packet.hand_joint_position, dtype=torch.float32)
    hand_joints_py = torch.einsum("ij,nj->ni", R_UNITY2PYTHON, hand_joints_unity)
    hand_joints_py = torch.cat([torch.zeros((1, 3)), hand_joints_py], dim=0)

    # Optional null-gesture filter: return uniform 1.0 probabilities when hand matches resting template
    is_null = False
    if null_hand_pose is not None:
        hand_root_quat = torch.as_tensor(telemetry_packet.hand_root_orientation, dtype=torch.float32).unsqueeze(0)
        hand_root_rot = unity_quat_to_matrix(hand_root_quat).squeeze(0)
        hand_wo_orientation = torch.einsum("ij,nj->ni", hand_root_rot.T, hand_joints_py).numpy()
        joint_distances = np.linalg.norm(hand_wo_orientation - null_hand_pose, axis=1)
        is_null = bool(np.all(joint_distances < null_threshold))

    # Object point clouds in world-rotated orientation (O @ p), matching grab_inference_0026 checkpoints
    obj_pcl = obj_dataset.get_pcl(obj_types, obj_rot_matrices)  # (N, 1024, 3)

    # Rotate hand joints into each object's local frame (O^T @ h)
    R_world_to_obj = obj_rot_matrices.transpose(1, 2)  # (N, 3, 3)
    hand_obs = hand_joints_py.unsqueeze(0).expand(num_objects, -1, -1)
    hand_in_obj_frame = torch.einsum("nij,nkj->nki", R_world_to_obj, hand_obs)

    if canonical_object:
        # Legacy mode for pre-0026 checkpoints trained with unrotated object point clouds
        obj_pcl = torch.einsum("nij,nkj->nki", R_world_to_obj, obj_pcl)

    if not is_null:
        with torch.no_grad():
            prediction = model(obj_pcl=obj_pcl, hand_joints=hand_in_obj_frame)
            obj_probs = torch.sigmoid(prediction["obj_logit"]).reshape(-1).tolist()
    else:
        obj_probs = [1.0] * num_objects

    # Placeholder zeros kept to match Unity CommandMessage binary layout
    obj_transls_np = np.zeros((num_objects, 3), dtype=np.float32)

    return CommandMessage(
        packetid=telemetry_packet.telemetry_packet_idx,
        object_count=num_objects,
        confidence_score=obj_probs,
        object_type_ids=object_type_ids,
        object_position=obj_transls_np,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time UDP inference server for DistanceGrasp Unity client.")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=_DEFAULT_CKPT,
        help="Path to InferenceNet checkpoint (.tar or .pt).",
    )
    parser.add_argument(
        "--null-pose",
        type=Path,
        default=_DEFAULT_NULL_POSE,
        help="Optional .npz file containing resting hand pose for null-gesture filtering.",
    )
    parser.add_argument(
        "--null-threshold",
        type=float,
        default=0.05,
        help="Per-joint distance threshold (m) for null-gesture detection.",
    )
    parser.add_argument("--ip", type=str, default="127.0.0.1", help="Unity client IP address.")
    parser.add_argument("--tx-port", type=int, default=20001, help="UDP port to send CommandMessage to Unity.")
    parser.add_argument("--rx-port", type=int, default=20002, help="UDP port to receive TelemetryMessage from Unity.")
    parser.add_argument(
        "--canonical-object",
        action="store_true",
        help="Rotate object point clouds back to canonical pose (only for legacy pre-0026 checkpoints).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    np.set_printoptions(precision=4, suppress=True)

    model = InferenceNet().to("cpu")
    model.load(args.ckpt, map_location="cpu")
    model.eval()

    obj_dataset = ObjectDataset()

    null_hand_pose = None
    if args.null_pose and args.null_pose.exists():
        null_hand_pose = np.load(args.null_pose)["hand_joint_position_wo_orientation"]
        print(f"[ app ] loaded null hand pose: {args.null_pose}")
    else:
        print(f"[ app ] null hand pose file not found ({args.null_pose}); null-gesture filtering disabled.")

    data_queue = queue.Queue()
    sock = UdpComms(
        ip=args.ip,
        out_queue=data_queue,
        tx_port=args.tx_port,
        rx_port=args.rx_port,
        enable_rx=True,
        suppress_warnings=True,
    )
    print(f"[ app ] listening on {args.ip}:{args.rx_port}, replying to {args.ip}:{args.tx_port}")

    first_packet = True
    while True:
        telemetry_packet = TelemetryMessage.from_bytes(data_queue.get())
        if first_packet:
            print(f"[ app ] connected! first packet idx={telemetry_packet.telemetry_packet_idx}, n_objects={telemetry_packet.object_count}")
            first_packet = False
        command_message = infer_frame(
            telemetry_packet=telemetry_packet,
            model=model,
            obj_dataset=obj_dataset,
            null_hand_pose=null_hand_pose,
            null_threshold=args.null_threshold,
            canonical_object=args.canonical_object,
        )
        sock.send(command_message.to_bytes())


if __name__ == "__main__":
    main()
