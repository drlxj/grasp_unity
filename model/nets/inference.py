from pathlib import Path
import pickle
import numpy as np
import torch
import torch.nn as nn

# Shared with training: the BPS basis the checkpoints were trained on.
_DEFAULT_BPS_PATH = Path(__file__).resolve().parents[2] / "learning" / "code" / "assets" / "unity_objects.npz"


class _DummyTomlkitObj:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _TomlkitSafeUnpickler(pickle.Unpickler):
    """Unpickler fallback for grab_inference_0026 .tar checkpoints saved with tomlkit scalars."""

    def find_class(self, module, name):
        if module.startswith("tomlkit"):
            return _DummyTomlkitObj
        return super().find_class(module, name)


class _TomlkitSafePickleModule:
    Unpickler = _TomlkitSafeUnpickler

    @staticmethod
    def load(file, **kwargs):
        return _TomlkitSafeUnpickler(file).load()


def load_checkpoint(ckpt_path, map_location="cpu"):
    """Load either a plain state_dict (.pt) or a grab_inference_0026 training checkpoint (.tar)."""
    try:
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    except Exception:
        try:
            ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        except ModuleNotFoundError as exc:
            if "tomlkit" not in str(exc):
                raise
            ckpt = torch.load(
                ckpt_path,
                map_location=map_location,
                weights_only=False,
                pickle_module=_TomlkitSafePickleModule,
            )
    return ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt


class InferenceNet(nn.Module):
    """Dual-branch grasp classifier matching grab_inference_0026's dual_branch.InferenceNet."""

    def __init__(self, bps_path=_DEFAULT_BPS_PATH):
        super().__init__()

        # Load every 4th basis point (4096 -> 1024), matching dual_branch.py's [:, ::4] slice
        basis = np.load(bps_path)["bps_basis"][::4]
        self.register_buffer("bps_basis", torch.from_numpy(basis).to(torch.float32), persistent=False)
        self._bps_cache = {}

        # Hand branch
        self.hand_mlp = nn.Sequential(
            nn.Linear(63, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )

        # Object branch
        self.obj_mlp = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
        )

        # Fusion + prediction head
        self.fusion_mlp = nn.Sequential(
            nn.Linear(256 * 2, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(64, 1),
        )

        total_params = sum(p.numel() for p in self.parameters())
        print(f"[ inference_net ] total trainable parameters : {total_params}")

    def _get_bps_cache_key(self, obj_pcl):
        shape = tuple(obj_pcl.shape)
        sample_points = obj_pcl[:min(5, shape[0]), :min(5, shape[1]), :].detach().cpu()
        return hash((shape, tuple(sample_points.flatten().tolist())))

    def _cached_bps_encode(self, obj_pcl):
        """Pure-PyTorch BPS distance encoding with a small LRU-like cache."""
        cache_key = self._get_bps_cache_key(obj_pcl)
        if cache_key in self._bps_cache:
            return self._bps_cache[cache_key]

        pcl = obj_pcl.to(device=self.bps_basis.device, dtype=torch.float32)
        basis = self.bps_basis.unsqueeze(0).expand(pcl.shape[0], -1, -1)
        # Exact Euclidean distance from each basis point to its nearest point in obj_pcl -> (N, 1024)
        obj_bps = torch.cdist(basis, pcl, compute_mode="donot_use_mm_for_euclid_dist").min(dim=-1).values

        if len(self._bps_cache) < 100:
            self._bps_cache[cache_key] = obj_bps
        return obj_bps

    def forward(self, hand_joints, obj_pcl):
        obj_bps = self._cached_bps_encode(obj_pcl)
        hand_joints_reshaped = hand_joints.reshape(-1, 63)

        h_emb = self.hand_mlp(hand_joints_reshaped)
        o_emb = self.obj_mlp(obj_bps)

        fused = torch.cat([h_emb, o_emb], dim=1)
        logit = self.fusion_mlp(fused)
        return {"obj_logit": logit, "obj_translation": None, "fused": fused}

    def load(self, ckpt_path, map_location="cpu"):
        state_dict = load_checkpoint(ckpt_path, map_location=map_location)
        self.load_state_dict(state_dict)
        print(f"[ inference_net ] loaded checkpoint: {ckpt_path}")
