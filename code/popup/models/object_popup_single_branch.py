"""
Single-branch grasp classifier: one MLP on the concatenated hand and object
features.
"""
import torch
import torch.nn as nn


class InferenceNet(nn.Module):
    def __init__(self):
        super().__init__()
        input_dim = 63 + 1024  # hand + object BPS = 1087

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=0.2),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=0.2),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.2),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(p=0.2),

            nn.Linear(64, 1)  # output logits
        )

    def get_inputs(self, batch, device):
        batch_size = len(batch["path"])
        return {
            "sbj_feats": batch["sbj_joint_pos"].to(device).reshape(batch_size, -1),  # (bs, 63)
            "obj_bps_wo_trans": batch["obj_bps_wo_trans"].to(device),                 # (bs, 4096)
        }

    def forward(self, inputs):
        hand_joints = inputs["sbj_feats"]
        obj_bps = inputs["obj_bps_wo_trans"][:, ::4]  # 4096 -> 1024

        x = torch.cat([hand_joints, obj_bps], dim=1)  # (bs, 1087)
        logits = self.mlp(x)

        return {"obj_logit": logits}
