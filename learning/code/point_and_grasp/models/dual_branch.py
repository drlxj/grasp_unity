"""
Dual-branch grasp classifier: the hand and the object get their own MLP, and a
fusion head turns the two embeddings into one logit.
"""
import torch
import torch.nn as nn


class InferenceNet(nn.Module):
    def __init__(self):
        super().__init__()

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
            nn.Linear(64, 1),  # output logits
        )

    def get_inputs(self, batch, device):
        batch_size = len(batch["path"])
        return {
            "sbj_feats": batch["sbj_joint_pos"].to(device).reshape(batch_size, -1),  # (bs, 63)
            "obj_bps_wo_trans": batch["obj_bps_wo_trans"].to(device),                # (bs, 4096)
        }

    def forward(self, inputs):
        hand_joints = inputs["sbj_feats"]
        obj_bps = inputs["obj_bps_wo_trans"][:, ::4]  # 4096 -> 1024

        h_emb = self.hand_mlp(hand_joints)
        o_emb = self.obj_mlp(obj_bps)

        fused = torch.cat([h_emb, o_emb], dim=1)
        logits = self.fusion_mlp(fused)

        return {"obj_logit": logits}
