from pathlib import Path

import numpy as np
import torch

# Shared with training: the point clouds the checkpoints were trained on.
UNITY_OBJECTS = Path(__file__).resolve().parents[2] / "learning" / "code" / "assets" / "unity_objects.npz"


class ObjectDataset:
    """Object point clouds by name, (1024, 3) each, in the right-handed Python frame."""

    def __init__(self, path=UNITY_OBJECTS):
        data = np.load(path)
        self.pcl = {str(name): torch.from_numpy(pcl) for name, pcl in zip(data["names"], data["pcl"])}

    def get_pcl(self, obj_names, rot_matrices):
        """The named objects' point clouds, each rotated by its (3, 3) matrix in rot_matrices: (N, 1024, 3)."""
        for name in obj_names:
            if name not in self.pcl:
                raise KeyError(f"Object '{name}' is not in {UNITY_OBJECTS.name}")
        pcl = torch.stack([self.pcl[name] for name in obj_names])
        return torch.einsum("nij, nmj -> nmi", rot_matrices, pcl)
