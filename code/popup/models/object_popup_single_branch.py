"""
Object pop-up models with and without class prediction.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from bps_torch.bps import bps_torch

from .pointnetv2 import PointNetv2, square_distance
from .pointnetv2_segmentation import PointNetv2Seg
from .decoders import DecoderPointNet2, DecoderPointNet2Seg, DecoderLogitNet
from .encoders import MLPEncoder

dtype_mapping = {
    "torch.float32": torch.float32, # float
    "torch.float64": torch.float64, # double
    "torch.float16": torch.float16,
    "torch.int32": torch.int32,
    "torch.int64": torch.int64,
}

class GrabNet(nn.Module):
    def __init__(self, ):
        super().__init__()

        latentD = 16
        in_bps = 1024
        in_pose = 60
        n_neurons = 512
        self.latentD = latentD

        # self.enc_bn0 = nn.BatchNorm1d(in_bps)
        self.enc_bn1 = nn.BatchNorm1d(in_bps + in_pose)
        self.enc_rb1 = ResBlock(in_bps + in_pose, n_neurons)
        self.enc_rb2 = ResBlock(n_neurons + in_bps + in_pose, n_neurons)

        self.enc_mu = nn.Linear(n_neurons, latentD)
        self.enc_var = nn.Linear(n_neurons, latentD)
        self.do = nn.Dropout(p=.1, inplace=False)

        self.dec_bn1 = nn.BatchNorm1d(in_bps + in_pose)  # normalize the bps_torch for object
        # self.dec_bn2 = nn.BatchNorm1d(in_pose)  # normalize the bps_torch for object
        self.dec_rb1 = ResBlock(latentD + in_bps + in_pose, n_neurons)
        self.dec_rb2 = ResBlock(n_neurons + latentD + in_bps + in_pose, n_neurons)

        self.dec_trans = nn.Linear(n_neurons, 3)

    def get_inputs(self, batch, device, n_counter=1):
        batch_size = len(batch["path"])

        obj_point_cloud = batch.get('obj_point_cloud').to(device)
        obj_bps = batch.get('obj_bps').to(device)
        obj_transl = batch.get('obj_translation').to(device)
        obj_bps_wo_transl = batch.get('obj_bps_wo_trans').to(device)
        obj_normals = batch.get('obj_normals').to(device) 

        # sbj_glb_rot = batch.get('sbj_glb_rot').to(device)
        sbj_joint_pos = batch.get('sbj_joint_pos').to(device)
        sbj_pcl = batch.get('sbj_point_cloud').to(device)
        # sbj_joint_rot = batch.get('sbj_joint_rot').to(device)
        # sbj_all_rot = torch.cat([sbj_glb_rot.unsqueeze(1), sbj_joint_rot], dim=1)

        # ============== Get counter objects
        obj_names = batch["object"]
        unique_obj_names = list(set(obj_names))

        # Create a mapping from all obj_name in the batch to unique index
        obj_name_to_idx = {name: idx for idx, name in enumerate(unique_obj_names)}
        unique_obj_indices = torch.tensor([obj_name_to_idx[name] for name in obj_names])

        # Mask: each row means which object is the current object (bs, n_obj_classes)
        mask = torch.eye(len(list(set(obj_names))), dtype=torch.bool)[unique_obj_indices]

        # Use the mask to filter out current obj_name and select random counterfactual obj_bps
        non_current_mask = ~mask
        selected_counter_obj_indices = torch.multinomial(non_current_mask.float(), n_counter) # (bs, n_counter)

        counter_batch_obj_indices = torch.tensor([obj_name_to_idx[name] for name in obj_names])

        selected_indices = []
        for i in range(selected_counter_obj_indices.shape[0]):            
            current_counter_obj_idx = selected_counter_obj_indices[i]
            for j in current_counter_obj_idx:
                all_choices = torch.where(counter_batch_obj_indices == j)[0]
                one_choice = torch.randint(0, len(all_choices), (1,))
                selected_indices.append(all_choices[one_choice])

        selected_indices = torch.tensor(selected_indices)

        counter_obj_pcl = batch["obj_point_cloud"][selected_indices].to(device).reshape(batch_size, n_counter, -1, 3) # (bs, n_counter, n_points, 3)
        counter_obj_bps = batch["obj_bps"][selected_indices].to(device).reshape(batch_size, n_counter, -1) # (bs, n_counter, n_bps)
        counter_obj_bps_wo_trans = batch["obj_bps_wo_trans"][selected_indices].to(device).reshape(batch_size, n_counter, -1) # (bs, n_counter, n_bps)
        counter_obj_name = [batch["object"][i] for i in selected_indices.detach().numpy()] 
        counter_obj_transl = batch["obj_translation"][selected_indices].to(device).reshape(batch_size, n_counter, 3) # (bs, n_counter, 3)

        inputs = {
            "obj_name": batch["object"],
            "sbj_feats": sbj_joint_pos.reshape(batch_size, -1),
            # "obj_pcl": obj_point_cloud,
            "obj_pcl_wo_transl": obj_point_cloud - obj_transl.unsqueeze(1),
            "obj_bps": obj_bps,
            "obj_transl": obj_transl,
            "obj_bps_wo_trans": obj_bps_wo_transl,
            "obj_normals": obj_normals,
            "counter_obj_name": counter_obj_name,
            "counter_obj_pcl": counter_obj_pcl,
            "counter_obj_pcl_wo_transl": counter_obj_pcl - counter_obj_transl.unsqueeze(2),
            "counter_obj_bps": counter_obj_bps,
            "counter_obj_transl": counter_obj_transl,
            "counter_obj_bps_wo_trans": counter_obj_bps_wo_trans,
        }
        return inputs
    
    def encode(self, bps_object, hand_joints):
        X = torch.cat([bps_object, hand_joints], dim=1)

        X0 = self.enc_bn1(X)
        X  = self.enc_rb1(X0, True)
        X  = self.enc_rb2(torch.cat([X0, X], dim=1), True)

        return torch.distributions.normal.Normal(self.enc_mu(X), F.softplus(self.enc_var(X)))
    
    def decode(self, Zin, bps_object_wo_transl, hand_joints):
        X = self.dec_bn1(bps_object_wo_transl)
        # o_bps = self.dec_bn1(bps_object_wo_transl)
        # o_hand = self.dec_bn2(hand_joints)

        cond = torch.cat([bps_object_wo_transl, hand_joints], dim=-1)
        o_cond = self.dec_bn1(cond)

        # X0 = torch.cat([Zin, o_bps, o_hand], dim=1)
        X0 = torch.cat([Zin, o_cond], dim=1)
        X = self.dec_rb1(X0, True)
        X = self.dec_rb2(torch.cat([X0, X], dim=1), True)

        trans = self.dec_trans(X)

        return {'obj_translation': trans}
    
    def forward(self, inputs):
        obj_bps = inputs["obj_bps"][:, ::4]
        hand_joints = inputs["sbj_feats"][:, 3:]
        obj_bps_wo_transl = inputs["obj_bps_wo_trans"][:, ::4]
        z = self.encode(obj_bps, hand_joints)
        z_s = z.rsample()

        trans = self.decode(z_s, obj_bps_wo_transl, hand_joints)
        results = {'mean': z.mean, 'std': z.scale}
        results.update(trans)
        return results
    
    def sample_poses(self, bps_object_wo_trans, hand_joints, seed=None):
        bs = bps_object_wo_trans.shape[0]
        np.random.seed(seed)
        dtype = bps_object_wo_trans.dtype
        device = bps_object_wo_trans.device
        self.eval()
        with torch.no_grad():
            Zgen = np.random.normal(0., 1., size=(bs, self.latentD))
            Zgen = torch.tensor(Zgen,dtype=dtype).to(device)

        return self.decode(Zgen, bps_object_wo_trans, hand_joints)
    

# class ResBlock(nn.Module):

#     def __init__(self,
#                  Fin,
#                  Fout,
#                  n_neurons=256):

#         super(ResBlock, self).__init__()
#         self.Fin = Fin
#         self.Fout = Fout

#         self.fc1 = nn.Linear(Fin, n_neurons)
#         self.bn1 = nn.BatchNorm1d(n_neurons)

#         self.fc2 = nn.Linear(n_neurons, Fout)
#         self.bn2 = nn.BatchNorm1d(Fout)

#         if Fin != Fout:
#             self.fc3 = nn.Linear(Fin, Fout)

#         self.ll = nn.LeakyReLU(negative_slope=0.2)

#     def forward(self, x, final_nl=True):
#         Xin = x if self.Fin == self.Fout else self.ll(self.fc3(x))

#         Xout = self.fc1(x)  # n_neurons
#         Xout = self.bn1(Xout)
#         Xout = self.ll(Xout)

#         Xout = self.fc2(Xout)
#         Xout = self.bn2(Xout)
#         Xout = Xin + Xout

#         if final_nl:
#             return self.ll(Xout)
#         return Xout

class ResBlock(nn.Module):

    def __init__(self,
                 Fin,
                 Fout,
                 n_neurons=256):

        super(ResBlock, self).__init__()
        self.Fin = Fin
        self.Fout = Fout

        self.fc1 = nn.Linear(Fin, n_neurons)
        # self.bn1 = nn.BatchNorm1d(n_neurons)

        self.fc2 = nn.Linear(n_neurons, Fout)
        # self.bn2 = nn.BatchNorm1d(Fout)

        if Fin != Fout:
            self.fc3 = nn.Linear(Fin, Fout)

        self.ll = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x, final_nl=True):
        Xin = x if self.Fin == self.Fout else self.ll(self.fc3(x))

        Xout = self.fc1(x)  # n_neurons
        # Xout = self.bn1(Xout)
        Xout = self.ll(Xout)

        Xout = self.fc2(Xout)
        # Xout = self.bn2(Xout)
        Xout = Xin + Xout

        if final_nl:
            return self.ll(Xout)
        return Xout
    


# class InferenceNet(nn.Module):
#     def __init__(self, bps_params, encoder_subject_params, encoder_subjectobject_params, decoder_params):
#         super().__init__()

#         # ==> ENCODER OBJECT
#         bps_fname = Path(bps_params["filepath"], "bps_new.npz")
#         bps_dtype = dtype_mapping[bps_params["dtype"]]
#         self.bps_basis = torch.from_numpy(np.load(bps_fname)["basis"]).to(bps_dtype)
#         self.bps = bps_torch(bps_type="custom", custom_basis=self.bps_basis)
#         # <===

#         # Hand branch
#         self.hand_mlp = nn.Sequential(
#             nn.Linear(63, 256),
#             nn.BatchNorm1d(256),
#             nn.ReLU(),
#             nn.Dropout(p=0.2),
#             nn.Linear(256, 256),
#             nn.BatchNorm1d(256),
#             nn.ReLU()
#         )

#         # Object branch
#         self.obj_mlp = nn.Sequential(
#             nn.Linear(1024, 512),
#             nn.BatchNorm1d(512),
#             nn.ReLU(),
#             nn.Dropout(p=0.2),
#             nn.Linear(512, 256),
#             nn.BatchNorm1d(256),
#             nn.ReLU()
#         )

#         # Fusion + prediction head
#         self.fusion_mlp = nn.Sequential(
#             nn.Linear(256 * 2, 128),
#             nn.BatchNorm1d(128),
#             nn.ReLU(),
#             nn.Dropout(p=0.2),
#             nn.Linear(128, 64),
#             nn.BatchNorm1d(64),
#             nn.ReLU(),
#             nn.Dropout(p=0.2),
#             nn.Linear(64, 1)  # output logits
#         )

#         self.compute_total_params()
    
#     def compute_total_params(self, str="inference_net"):
#         params = 0
#         for p in list(self.parameters()):
#             params += np.prod(list(p.size()))
#         self.total_params = params
#         print(f"[ {str} ] total trainable parameters : {self.total_params}")
        
#     def get_inputs(self, batch, device, n_counter=1):
#         batch_size = len(batch["path"])

#         obj_point_cloud = batch.get('obj_point_cloud').to(device)
#         obj_transl = batch.get('obj_translation').to(device) 
#         obj_bps_wo_transl = batch.get('obj_bps_wo_trans').to(device)

#         # sbj_glb_rot = batch.get('sbj_glb_rot').to(device)
#         sbj_joint_pos = batch.get('sbj_joint_pos').to(device)

#         label = batch.get('label').to(device)

#         # pos_obj_point_cloud = batch.get('pos_obj_point_cloud').to(device)
#         # pos_obj_bps_wo_trans = batch.get('pos_obj_bps_wo_trans').to(device)
#         # pos_hand_joints = batch.get('pos_hand_joints').to(device)
#         # pos_label = batch.get('pos_label').to(device)
#         # is_ignore = batch.get('is_ignore').to(device)
       

#         inputs = {
#             "obj_name": batch["object"],
#             "sbj_feats": sbj_joint_pos.reshape(batch_size, -1),
#             # "obj_pcl": obj_point_cloud,
#             "obj_pcl_wo_transl": obj_point_cloud - obj_transl.unsqueeze(1),
#             "obj_bps_wo_trans": obj_bps_wo_transl,
#             "obj_transl": obj_transl,
#             "label": label,
#             # "pos_obj_point_cloud": pos_obj_point_cloud,
#             # "pos_obj_bps_wo_trans": pos_obj_bps_wo_trans,
#             # "pos_hand_joints": pos_hand_joints,
#             # "pos_label": pos_label,
#             # "is_ignore": is_ignore
#         }
#         return inputs
    
#     # V1
#     def forward(self, inputs, mode="infer", n_counter=1, is_pair=False, is_training=False):
#         obj_bps = inputs["obj_bps_wo_trans"]
#         hand_joints = inputs["sbj_feats"] #[:, 3:]

#         h_emb = self.hand_mlp(hand_joints)
#         o_emb = self.obj_mlp(obj_bps[:, ::4])

       
#         fused = torch.cat([h_emb, o_emb], dim=1) 
#         logits = self.fusion_mlp(fused)
#         # position = self.decoder_position(enc)
        

#         predictions = {"obj_logit": logits, "obj_translation": None}
#         # if is_pair:
#         #     pos_obj_bps = inputs["pos_obj_bps_wo_trans"]
#         #     pos_hand_bps = inputs["pos_hand_joints"].reshape(-1, 63)
#         #     pos_h_emb = self.hand_mlp(pos_hand_bps)
#         #     pos_o_emb = self.obj_mlp(pos_obj_bps[:, ::4])
#         #     pos_fused = torch.cat([pos_h_emb, pos_o_emb], dim=1)
#         #     pos_logit = self.fusion_mlp(pos_fused)
#         #     predictions["pos_obj_logit"] = pos_logit

#         return predictions



class InferenceNet(nn.Module):
    def __init__(self, bps_params, encoder_subject_params, encoder_subjectobject_params, decoder_params):
        super().__init__()
        input_dim = 63 + 1024  # hand + object BPS = 1087

        # ==> ENCODER OBJECT
        bps_fname = Path(bps_params["filepath"], "bps_new.npz")
        bps_dtype = dtype_mapping[bps_params["dtype"]]
        self.bps_basis = torch.from_numpy(np.load(bps_fname)["basis"]).to(bps_dtype)
        self.bps = bps_torch(bps_type="custom", custom_basis=self.bps_basis)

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
    
        self.compute_total_params()
    
    def compute_total_params(self, str="inference_net"):
        params = 0
        for p in list(self.parameters()):
            params += np.prod(list(p.size()))
        self.total_params = params
        print(f"[ {str} ] total trainable parameters : {self.total_params}")
        
    def get_inputs(self, batch, device, n_counter=1):
        batch_size = len(batch["path"])

        obj_point_cloud = batch.get('obj_point_cloud').to(device)
        obj_transl = batch.get('obj_translation').to(device) 
        obj_bps_wo_transl = batch.get('obj_bps_wo_trans').to(device)

        # sbj_glb_rot = batch.get('sbj_glb_rot').to(device)
        sbj_joint_pos = batch.get('sbj_joint_pos').to(device)

        label = batch.get('label').to(device)

        # pos_obj_point_cloud = batch.get('pos_obj_point_cloud').to(device)
        # pos_obj_bps_wo_trans = batch.get('pos_obj_bps_wo_trans').to(device)
        # pos_hand_joints = batch.get('pos_hand_joints').to(device)
        # pos_label = batch.get('pos_label').to(device)
        # is_ignore = batch.get('is_ignore').to(device)
       

        inputs = {
            "obj_name": batch["object"],
            "sbj_feats": sbj_joint_pos.reshape(batch_size, -1),
            # "obj_pcl": obj_point_cloud,
            "obj_pcl_wo_transl": obj_point_cloud - obj_transl.unsqueeze(1),
            "obj_bps_wo_trans": obj_bps_wo_transl,
            "obj_transl": obj_transl,
            "label": label,
            # "pos_obj_point_cloud": pos_obj_point_cloud,
            # "pos_obj_bps_wo_trans": pos_obj_bps_wo_trans,
            # "pos_hand_joints": pos_hand_joints,
            # "pos_label": pos_label,
            # "is_ignore": is_ignore
        }
        return inputs

    def forward(self, inputs, mode="infer", n_counter=1, is_pair=False, is_training=False):
        obj_bps = inputs["obj_bps_wo_trans"]
        hand_joints = inputs["sbj_feats"] #[:, 3:]

        x  = torch.cat([hand_joints, obj_bps[:, ::4]], dim=1)  # [B, 1087]
        logits = self.mlp(x)

        predictions = {"obj_logit": logits, "obj_translation": None}
        return predictions
