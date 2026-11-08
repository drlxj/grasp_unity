"""
Dual-branch grasp classifier: the hand and the object get their own MLP, and a
fusion head turns the two embeddings into one logit.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from bps_torch.bps import bps_torch

dtype_mapping = {
    "torch.float32": torch.float32,
    "torch.float64": torch.float64,
    "torch.float16": torch.float16,
    "torch.int32": torch.int32,
    "torch.int64": torch.int64,
}


class InferenceNet(nn.Module):
    def __init__(self, bps_params, encoder_subject_params, encoder_subjectobject_params, decoder_params):
        super().__init__()

        # BPS basis the object features were computed with
        bps_fname = Path(bps_params["filepath"], "bps_new.npz")
        bps_dtype = dtype_mapping[bps_params["dtype"]]
        self.bps_basis = torch.from_numpy(np.load(bps_fname)["basis"]).to(bps_dtype)
        self.bps = bps_torch(bps_type="custom", custom_basis=self.bps_basis)

        # Hand branch
        self.hand_mlp = nn.Sequential(
            nn.Linear(63, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU()
        )

        # Object branch
        self.obj_mlp = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU()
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
            nn.Linear(64, 1)  # output logits
        )

        self.compute_total_params()

    def compute_total_params(self, str="inference_net"):
        params = 0
        for p in list(self.parameters()):
            params += np.prod(list(p.size()))
        self.total_params = params
        print(f"[ {str} ] total trainable parameters : {self.total_params}")

    def get_inputs(self, batch, device, n_counter=1):
        batch_size = len(batch["path"])
        return {
            "sbj_feats": batch["sbj_joint_pos"].to(device).reshape(batch_size, -1),  # (bs, 63)
            "obj_bps_wo_trans": batch["obj_bps_wo_trans"].to(device),                 # (bs, 4096)
        }

    def forward(self, inputs, **kwargs):
        hand_joints = inputs["sbj_feats"]
        obj_bps = inputs["obj_bps_wo_trans"][:, ::4]  # 4096 -> 1024

        h_emb = self.hand_mlp(hand_joints)
        o_emb = self.obj_mlp(obj_bps)

        fused = torch.cat([h_emb, o_emb], dim=1)
        logits = self.fusion_mlp(fused)

        return {"obj_logit": logits, "obj_translation": None}
