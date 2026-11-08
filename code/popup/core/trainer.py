import logging
from collections import defaultdict
from pathlib import Path
import time

from matplotlib import pyplot as plt
import numpy as np
import torch
import torch.optim as optim
import tqdm
import wandb
import torch.nn as nn
from torch.nn import functional as F
from ..utils.train_tools import point2point_signed
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix


class Trainer(object):
    def __init__(
        self, model, device, train_loader, val_loader, cfg, generator, optimizer='Adam'
    ):
        self.model = model.to(device)
        self.device = device
        if optimizer == 'Adam':
            self.optimizer = optim.Adam(self.model.parameters(), lr=cfg.lr, betas=(0.5, 0.99), weight_decay=1e-4)
        else:
            raise NotImplementedError(f"No implementation for {optimizer} optimizer.")

        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        # self.test_loader = test_loader

        self.exp_folder = cfg.exp_folder
        self.checkpoints_folder = cfg.checkpoints_folder
        self.checkpoints_folder.mkdir(exist_ok=True)

        self.loss_weights = cfg.loss_weights

        if self.cfg.lr_scheduler == "multistep":
            self.lr_scheduler = optim.lr_scheduler.MultiStepLR(self.optimizer, **self.cfg.lr_scheduler_params)
        elif self.cfg.lr_scheduler == "step":
            self.lr_scheduler = optim.lr_scheduler.StepLR(self.optimizer, **self.cfg.lr_scheduler_params)
        else:
            self.lr_scheduler = None
        # self.clipping = 1.0

        # self.lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'min')

        # generator instance for intermediate evaluation
        self.generator = generator
        self.center = None

        self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.5))
        # self.bce_loss = FocalLoss(gamma=2.0, alpha=0.60)

    def train_step(self, batch, epoch):
        n_counter=1
        self.model.train()
        inputs = self.model.get_inputs(batch, self.device, n_counter)
        output = self.get_outputs(inputs, n_counter, is_training=True)
        loss, wandb_losses = self.compute_loss(batch, output)
        # output = self.get_outputs(inputs)
        # loss, wandb_losses = self.loss_cvae(batch, output)
        self.optimizer.zero_grad()
        loss.backward()
        # for param in self.model.parameters():
        #     param.grad.data.clamp_(-self.clipping, self.clipping)
        self.optimizer.step()

        return wandb_losses
    

    def get_outputs(self, inputs, n_counter=1, is_training=False):
        # n_counter = 1 for training, 19 for evaluation
        if self.cfg.model_name == "infer":
            output = self.model(inputs, mode="infer", n_counter=n_counter, is_pair=True, is_training=is_training)

        elif self.cfg.model_name == "pos":
            output = self.model(inputs, mode="pos")

        return output
    
    def loss_cvae(self, batch, output):
        batch_size = len(batch["path"])
        dtype = batch["sbj_joint_pos"].dtype
        q_z = torch.distributions.normal.Normal(output['mean'], output['std'])
        ########## KL loss
        p_z = torch.distributions.normal.Normal(
            loc=torch.tensor(np.zeros([batch_size, 16]), requires_grad=False).to(self.device).type(dtype),
            scale=torch.tensor(np.ones([batch_size, 16]), requires_grad=False).to(self.device).type(dtype))
        loss_kl =  torch.mean(torch.sum(torch.distributions.kl.kl_divergence(q_z, p_z), dim=[1]))

        obj_tranl = output['obj_translation']
        obj_tranl_gt = batch["obj_translation"].to(self.device)
        hand_joints_gt = batch["sbj_joint_pos"].to(self.device)
        object_normals_gt = batch["obj_normals"].to(self.device)
        object_points_gt = batch["obj_point_cloud"].to(self.device)
        object_points_pred = batch["obj_point_cloud"].to(self.device) + (obj_tranl - obj_tranl_gt).unsqueeze(1)

        # x2y: (signed) distance from x to y (indicates whether x is inside y)
        o2h_gt, h2o_signed_gt, _ = point2point_signed(hand_joints_gt, object_points_gt, y_normals=object_normals_gt)
        o2h, h2o_signed, _ = point2point_signed(hand_joints_gt, object_points_pred, y_normals=object_normals_gt)

        # addaptive weight for penetration and contact verts
        w_dist = (h2o_signed_gt < 0.01) * (h2o_signed_gt > -0.005)
        w_dist_neg = h2o_signed < 0.
        w = w_dist.clone()
        w[~w_dist] = .1 # less weight for far away vertices
        w[w_dist_neg] = 1.5 # more weight for penetration
        ######### contact loss
        loss_dist_o = torch.mean(torch.abs(o2h.abs() - o2h_gt.abs()))
        loss_dist_h = torch.mean(torch.einsum('ij,ij->ij', torch.abs(h2o_signed - h2o_signed_gt), w))

        ########## trans loss
        loss_trans = F.mse_loss(obj_tranl, obj_tranl_gt)

        loss_dict = {'loss_kl': loss_kl,
                     'obj_translation': loss_trans,
                     'penetration': 10*loss_dist_h,
                     'loss_dist_h': 35*loss_dist_o,
                     }

        loss_total = torch.stack(list(loss_dict.values())).sum()
        loss_dict['total'] = loss_total


        wandb_losses = {}
        for key, value in loss_dict.items():
            wandb_losses[key] = value.detach().cpu().item()

        return loss_total, wandb_losses

    # def compute_loss(self, batch, output):
    #     device = self.device

    #     # calculate losses
    #     loss = 0
    #     wandb_losses = {}
    #     batch_size = len(batch["path"])

    #     hand_joints_gt = batch["sbj_joint_pos"].to(device)
    #     object_normals_gt = batch["obj_normals"].to(device)
    #     obj_tranl_gt = batch["obj_translation"].to(device)

    #     if output['obj_translation'] is not None:
    #         obj_tranl = output['obj_translation']

    #         object_points_gt = batch["obj_point_cloud"].to(device)
    #         o2h_gt, h2o_signed_gt, _ = point2point_signed(hand_joints_gt, object_points_gt, y_normals=object_normals_gt)

    #         object_points_pred = batch["obj_point_cloud"].to(device) + (obj_tranl - obj_tranl_gt).unsqueeze(1)
    #         o2h, h2o_signed, _ = point2point_signed(hand_joints_gt, object_points_pred, y_normals=object_normals_gt)

    #     for key, weight in self.loss_weights.items():
    #         if key == "obj_translation":
    #             loss_i = F.mse_loss(obj_tranl, obj_tranl_gt)
    #         elif key == "obj_logit":
    #             # cross entropy loss
    #             loss_i = -1.0 * (torch.mean(torch.log(output[key])) + torch.mean(torch.log(1 - output['counter_obj_logit'])))
    #             pct_low_conf_pos = torch.mean((output[key] < 0.7).float())
    #             pct_high_conf_neg = torch.mean((output['counter_obj_logit'] > 0.5).float())
    #         elif key == "regular":
    #             loss_i = sum(torch.sum(torch.square(param)) for param in self.model.parameters())
    #         elif key == "penetration":
    #             # addaptive weight for penetration and contact verts
    #             w_dist = (h2o_signed_gt < 0.01) * (h2o_signed_gt > -0.005)
    #             w_dist_neg = h2o_signed < 0.
    #             w = w_dist.clone()
    #             w[~w_dist] = .1 # less weight for far away vertices
    #             w[w_dist_neg] = 1.5 # more weight for penetration
    #             loss_i = torch.mean(torch.einsum('ij,ij->ij', torch.abs(h2o_signed - h2o_signed_gt), w))
    #         elif key == "contact":
    #             loss_i = torch.mean(torch.abs((o2h.abs()-o2h_gt.abs())))
    #         else:
    #             raise NotImplementedError(f"No implementation for {key} loss.")

    #         loss_i = loss_i.mean()
    #         loss += weight * loss_i
    #         wandb_losses[key] = loss_i.detach().cpu().item()

    #     wandb_losses["total"] = loss.detach().cpu().item()
    #     # wandb_losses["Low Confidence on Positives (<0.7)"] = pct_low_conf_pos.detach().cpu().item()
    #     # wandb_losses["High Confidence on Negatives (>0.5)"] = pct_high_conf_neg.detach().cpu().item()

    #     # yidx_near_expanded = oidx_near.view(batch_size, 21, 1).expand(batch_size, 21, 3)
    #     # closest_object_points = object_points.gather(1, yidx_near_expanded)
    #     # closest_distances = torch.norm(hand_joints - closest_object_points, dim=2) 

    #     return loss, wandb_losses

    def compute_loss(self, batch, output):
        device = self.device

        # calculate losses
        loss = 0
        wandb_losses = {}
        batch_size = len(batch["path"])

        hand_joints_gt = batch["sbj_joint_pos"].to(device)
        # object_normals_gt = batch["obj_normals"].to(device)
        obj_tranl_gt = batch["obj_translation"].to(device)

        if output['obj_translation'] is not None:
            obj_tranl = output['obj_translation']

            # object_points_gt = batch["obj_point_cloud"].to(device)
            # o2h_gt, h2o_signed_gt, _ = point2point_signed(hand_joints_gt, object_points_gt, y_normals=object_normals_gt)

            # object_points_pred = batch["obj_point_cloud"].to(device) + (obj_tranl - obj_tranl_gt).unsqueeze(1)
            # o2h, h2o_signed, _ = point2point_signed(hand_joints_gt, object_points_pred, y_normals=object_normals_gt)

        for key, weight in self.loss_weights.items():
            if key == "obj_translation":
                loss_i = F.mse_loss(obj_tranl, obj_tranl_gt)
            elif key == "obj_logit":                
                # loss_i = -1.0 * (torch.mean(torch.log(output[key])) + torch.mean(torch.log(1 - output['counter_obj_logit'])))
                
                # pos_mask = batch["label"] == 1
                # neg_mask = batch["label"] == 0
                # loss_i = -1.0 * (torch.mean(torch.log(output[key][pos_mask])) + torch.mean(torch.log(1 - output[key][neg_mask])))

                loss_i = self.bce_loss(output[key].squeeze(), batch["label"].float().to(self.device))

                # pct_low_conf_pos = torch.mean((output[key][pos_mask] < 0.7).float())
                # pct_high_conf_neg = torch.mean((output[key][neg_mask] > 0.5).float())
                # wandb_losses["Low Confidence on Positives (<0.7)"] = pct_low_conf_pos.detach().cpu().item()
                # wandb_losses["High Confidence on Negatives (>0.5)"] = pct_high_conf_neg.detach().cpu().item()
            elif key == "regular":
                loss_i = sum(torch.sum(torch.square(param)) for param in self.model.parameters())
            elif key == 'penetration':
                pass
            elif key == "pair":
                loss_i = (1 - batch['is_ignore'].to(self.device).float() )* F.softplus(-(output["pos_obj_logit"] - output["obj_logit"])).squeeze()
            else:
                raise NotImplementedError(f"No implementation for {key} loss.")

            loss_i = loss_i.mean()
            loss += weight * loss_i
            wandb_losses[key] = loss_i.detach().cpu().item()

        wandb_losses["total"] = loss.detach().cpu().item()

        # yidx_near_expanded = oidx_near.view(batch_size, 21, 1).expand(batch_size, 21, 3)
        # closest_object_points = object_points.gather(1, yidx_near_expanded)
        # closest_distances = torch.norm(hand_joints - closest_object_points, dim=2) 

        return loss, wandb_losses

    def train_model(self, epochs):
        start = self.load_checkpoint()

        tqdm_bar_outer = tqdm.tqdm(range(start, epochs), total=len(range(start, epochs)), ncols=80)
        for epoch in tqdm_bar_outer:
            train_log = defaultdict(float)

            tqdm_bar = tqdm.tqdm(self.train_loader, total=len(self.train_loader), ncols=80, leave=False)
            for batch in tqdm_bar:
                train_losses = self.train_step(batch, epoch)
                tqdm_bar.set_description("Loss: {:.3f}".format(train_losses["total"]))
                for k, v in train_losses.items():
                    train_log[k] += v

            train_log = {f"TRAIN_{k}": v / len(self.train_loader) for k, v in train_log.items()}
            train_log["epoch"] = epoch

            if epoch % 1 == 0:
                self.save_checkpoint(epoch)

            if epoch % 1 == 0:
                # TODO: for pos : comment
                val_log, fig = self.eval_model(epoch, n_counter=1, has_figure=True)
                train_log.update(val_log)

                
                self.model.train()

                # TODO: for pos : comment
                # Handle multiple figures for wandb
                if wandb.run is not None:
                    # Log ECE histogram
                    if len(fig) > 0:
                        wandb.log({"ece_histogram": wandb.Image(fig[0], caption=f"ECE Histogram")})
                        plt.close(fig[0])
                    
                    # Log threshold plot
                    if len(fig) > 1:
                        wandb.log({"threshold_plot": wandb.Image(fig[1], caption=f"Threshold Sweep Plot")})
                        plt.close(fig[1])
                    
                    # Log per-object metrics plot
                    if len(fig) > 2:
                        wandb.log({"per_object_metrics": wandb.Image(fig[2], caption=f"Per-Object Performance Metrics")})
                        plt.close(fig[2])
                
            
            if wandb.run is not None:
                wandb.log(train_log)
                # if fig is not None:
                #     wandb.log({"unity_ece_histogram": wandb.Image(fig, caption=f"ECE Histogram")})
                #     plt.close(fig)
    
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()



    def save_checkpoint(self, epoch):
        path = self.checkpoints_folder / f'epoch_{epoch:04d}.tar'
        torch.save({
            'epoch':epoch,'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None,
        }, path)

    def load_checkpoint(self):
        if self.cfg.checkpoint_path is None:
            return 0
        logging.info(f'Loaded checkpoint from: {self.cfg.checkpoint_path}')
        checkpoint = torch.load(self.cfg.checkpoint_path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch = checkpoint['epoch']

        scheduler_state_dict = checkpoint.get("scheduler_state_dict", None)
        if self.lr_scheduler is not None and scheduler_state_dict is not None:
            self.lr_scheduler.load_state_dict(scheduler_state_dict)
        return epoch


    def compute_metrics(self, batch, n_counter=1):
        inputs = self.model.get_inputs(batch, self.device, n_counter)
        output = self.get_outputs(inputs, n_counter)
        output['obj_logit'] = torch.sigmoid(output['obj_logit'])  # Apply sigmoid to logits
        # output = self.get_outputs(inputs, is_training=False)
        loss, wandb_losses = self.compute_loss(batch, output)

        probs, labels = None, None
        tmp_metrics, tmp_counters = {}, {}
        if self.cfg.model_name == "infer":
            probs = output["obj_logit"]
            labels = batch['label'].to(self.device)

            # Return metrics and counters
            tmp_metrics = {}
            tmp_counters = {}

        return wandb_losses, tmp_metrics, tmp_counters, probs, labels
    
    
    def compute_per_object_metrics_dataset(self, all_object_probs, all_object_labels, all_object_names):
        """
        Compute accuracy, precision, and recall for each object across the entire dataset
        and create visualization plots for wandb
        
        Args:
            all_object_probs: All probabilities from the entire dataset
            all_object_labels: All labels from the entire dataset  
            all_object_names: All object names from the entire dataset
            
        Returns:
            dict: Dictionary with per-object metrics
        """
        # Convert to numpy if needed
        if isinstance(all_object_probs, torch.Tensor):
            all_object_probs = all_object_probs.cpu().numpy()
        if isinstance(all_object_labels, torch.Tensor):
            all_object_labels = all_object_labels.cpu().numpy()
        
        # Ensure labels are integers (0 or 1)
        all_object_labels = all_object_labels.astype(int)
    
        # Create object-wise metrics dictionary
        object_metrics = {}
        
        # Store data for plotting
        object_names_list = []
        accuracies = []
        precisions = []
        recalls = []
        f1_scores = []
        pos_ratios = []
        eces = []
        
        # Compute metrics for each object
        for obj_name in set(all_object_names):
            # Find indices where this object appears
            obj_indices = [i for i, obj in enumerate(all_object_names) if obj == obj_name]
            
            if len(obj_indices) == 0:
                continue
                
            # Get probabilities and labels for this object
            obj_probs = all_object_probs[obj_indices]
            obj_labels = all_object_labels[obj_indices]
            
            # Compute metrics for this object
            obj_preds = (obj_probs >= 0.5).astype(int)
            
            # Calculate metrics
            obj_acc = (obj_labels == obj_preds).mean()
            
            obj_precision = precision_score(obj_labels, obj_preds)
            obj_recall = recall_score(obj_labels, obj_preds)
            obj_f1 = f1_score(obj_labels, obj_preds)
            
            # Calculate ECE using existing code logic
            obj_ece = self._compute_ece_single_object(obj_probs, obj_labels)
            
            # Store metrics with object name prefix
            object_metrics[f"obj_{obj_name}_accuracy"] = obj_acc
            object_metrics[f"obj_{obj_name}_precision"] = obj_precision
            object_metrics[f"obj_{obj_name}_recall"] = obj_recall
            object_metrics[f"obj_{obj_name}_f1"] = obj_f1
            object_metrics[f"obj_{obj_name}_pos_ratio"] = sum(obj_labels) / len(obj_indices)
            object_metrics[f"obj_{obj_name}_ece"] = obj_ece
            
            # Store data for plotting
            object_names_list.append(obj_name)
            accuracies.append(obj_acc)
            precisions.append(obj_precision)
            recalls.append(obj_recall)
            f1_scores.append(obj_f1)
            pos_ratios.append(sum(obj_labels) / len(obj_indices))
            eces.append(obj_ece)
        
        # Sort all data by object name alphabetically
        sorted_indices = sorted(range(len(object_names_list)), key=lambda i: object_names_list[i])
        object_names_list = [object_names_list[i] for i in sorted_indices]
        accuracies = [accuracies[i] for i in sorted_indices]
        precisions = [precisions[i] for i in sorted_indices]
        recalls = [recalls[i] for i in sorted_indices]
        f1_scores = [f1_scores[i] for i in sorted_indices]
        pos_ratios = [pos_ratios[i] for i in sorted_indices]
        eces = [eces[i] for i in sorted_indices]
        
        # Create visualization plots
        if len(object_names_list) > 0:
            # Create subplots for different metrics (2x3 layout to include ECE)
            fig, axes = plt.subplots(2, 3, figsize=(26, 12))
            fig.suptitle('Per-Object Performance Metrics', fontsize=16, fontweight='bold')
            
            # Accuracy plot
            axes[0, 0].bar(object_names_list, accuracies, color='skyblue', alpha=0.7)
            axes[0, 0].set_title('Accuracy by Object')
            axes[0, 0].set_ylabel('Accuracy')
            axes[0, 0].tick_params(axis='x', rotation=60)
            axes[0, 0].set_ylim(0, 1)
            axes[0, 0].grid(True, alpha=0.3)
            
            # Precision plot
            axes[0, 1].bar(object_names_list, precisions, color='lightgreen', alpha=0.7)
            axes[0, 1].set_title('Precision by Object')
            axes[0, 1].set_ylabel('Precision')
            axes[0, 1].tick_params(axis='x', rotation=60)
            axes[0, 1].set_ylim(0, 1)
            axes[0, 1].grid(True, alpha=0.3)
            
            # Recall plot
            axes[0, 2].bar(object_names_list, recalls, color='lightcoral', alpha=0.7)
            axes[0, 2].set_title('Recall by Object')
            axes[0, 2].set_ylabel('Recall')
            axes[0, 2].tick_params(axis='x', rotation=60)
            axes[0, 2].set_ylim(0, 1)
            axes[0, 2].grid(True, alpha=0.3)
            
            # F1-Score plot
            axes[1, 0].bar(object_names_list, f1_scores, color='gold', alpha=0.7)
            axes[1, 0].set_title('F1-Score by Object')
            axes[1, 0].set_ylabel('F1-Score')
            axes[1, 0].tick_params(axis='x', rotation=60)
            axes[1, 0].set_ylim(0, 1)
            axes[1, 0].grid(True, alpha=0.3)
            
            # ECE plot
            axes[1, 1].bar(object_names_list, eces, color='purple', alpha=0.7)
            axes[1, 1].set_title('ECE by Object')
            axes[1, 1].set_ylabel('ECE (Expected Calibration Error)')
            axes[1, 1].tick_params(axis='x', rotation=60)
            axes[1, 1].set_ylim(0, max(eces) * 1.1 if eces else 0.1)
            axes[1, 1].grid(True, alpha=0.3)
            
            # Positive ratio plot
            axes[1, 2].bar(object_names_list, pos_ratios, color='orange', alpha=0.7)
            axes[1, 2].set_title('Positive Ratio by Object')
            axes[1, 2].set_ylabel('Positive Ratio')
            axes[1, 2].tick_params(axis='x', rotation=60)
            axes[1, 2].set_ylim(0, 1)
            axes[1, 2].grid(True, alpha=0.3)
            
            # Adjust layout
            plt.tight_layout()
            
            # Store the figure for wandb
            object_metrics['per_object_metrics_plot'] = fig
        
        return object_metrics
    
    def _compute_ece_single_object(self, probs, labels, n_bins=10):
        """
        Compute ECE for a single object using the same logic as generator.compute_ece
        
        Args:
            probs: Probabilities for this object
            labels: Labels for this object
            n_bins: Number of bins for calibration
            
        Returns:
            float: ECE value
        """
        bins = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bins[:-1]
        bin_uppers = bins[1:]

        ece = 0.0

        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (probs >= bin_lower) & (probs < bin_upper)
            prop_in_bin = in_bin.mean()

            if prop_in_bin > 0:
                accuracy_in_bin = labels[in_bin].mean()
                avg_confidence_in_bin = probs[in_bin].mean()

                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

        return ece


    def compute_classification_metrics(self, y_true, y_prob, threshold=0.5):
        # Convert tensors to numpy arrays (if using PyTorch)
        if isinstance(y_true, torch.Tensor):
            y_true = y_true.cpu().numpy()
        if isinstance(y_prob, torch.Tensor):
            y_prob = y_prob.cpu().numpy()
        
        # Convert probabilities to binary predictions using threshold
        y_pred = (y_prob >= threshold).astype(int)
        
        # Compute Metrics
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        auc_roc = roc_auc_score(y_true, y_prob)  # Uses probabilities instead of hard labels
        cm = confusion_matrix(y_true, y_pred)
        acc = (y_true == y_pred).mean()

        # Custom metric 1: % of true positives with low predicted prob (< 0.7)
        mask_pos = y_true == 1
        low_conf_pos = (y_prob[mask_pos] < 0.7).sum()
        pct_low_conf_pos = low_conf_pos / mask_pos.sum() if mask_pos.sum() > 0 else 0.0

        # Custom metric 2: % of true negatives with high predicted prob (> 0.5)
        mask_neg = y_true == 0
        high_conf_neg = (y_prob[mask_neg] > 0.5).sum()
        pct_high_conf_neg = high_conf_neg / mask_neg.sum() if mask_neg.sum() > 0 else 0.0

        metrics = {
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "AUC-ROC": auc_roc,
            # "Confusion Matrix": cm,
            "Low Confidence on Positives (<0.7)": pct_low_conf_pos,
            "High Confidence on Negatives (>0.5)": pct_high_conf_neg,
            "Accuracy": acc
        }
        
        return metrics
    
    def sweep_threshold(self, probs, labels, thresholds=np.linspace(0.1, 0.9, 20), fpath=None):
        fig_path = fpath if fpath is not None else self.cfg.exp_folder / "visualization" / "calibration"
        fig_path.mkdir(parents=True, exist_ok=True)
        
        precision_list, recall_list, f1_list = [], [], []

        probs = probs.detach().cpu().numpy() if isinstance(probs, torch.Tensor) else probs
        labels = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else labels

        for t in thresholds:
            preds = (probs >= t).astype(int)
            precision_list.append(precision_score(labels, preds, zero_division=0))
            recall_list.append(recall_score(labels, preds, zero_division=0))
            f1_list.append(f1_score(labels, preds, zero_division=0))

        fig = plt.figure(figsize=(8, 6))
        plt.plot(thresholds, precision_list, label='Precision')
        plt.plot(thresholds, recall_list, label='Recall')
        plt.plot(thresholds, f1_list, label='F1 Score')
        plt.xlabel("Threshold")
        plt.ylabel("Score")
        plt.title("Threshold Sweep for Classification")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_path / "threshold_plot.png", dpi=300,)
        return fig

    def eval_trial_accuracy_by_ranking(self, trial_group_logits):
        top1_correct, top3_correct = 0, 0
        total_trials = len(trial_group_logits)

        for trial_id, entries in trial_group_logits.items():
            entries.sort(key=lambda x: x["logit"], reverse=True)
            if entries[0]["is_target"]:
                top1_correct += 1
            if any(e["is_target"] for e in entries[:3]):
                top3_correct += 1

        top1_acc = top1_correct / total_trials if total_trials > 0 else 0.0
        top3_acc = top3_correct / total_trials if total_trials > 0 else 0.0
        print(f"[Trial Ranking Eval] Top-1: {top1_acc:.2%}, Top-3: {top3_acc:.2%}")
        return top1_acc, top3_acc
    
    def val_step(self, batch, n_counter):
        with torch.no_grad():
            val_metrics, val_counters = {}, {}
            wandb_losses, tmp_metrics, tmp_counters, probs, labels = self.compute_metrics(batch, n_counter)
            if self.cfg.model_name == "infer":
                val_metrics.update(tmp_metrics)
                val_counters.update(tmp_counters)
            
        return wandb_losses, val_metrics, val_counters, probs, labels
    
    def eval_model(self, epoch, n_counter=1, has_figure=False):
        self.model.eval()
        val_log = defaultdict(float)
        tqdm_bar = tqdm.tqdm(self.val_loader, total=len(self.val_loader), ncols=80, leave=False)
        val_metrics, val_counters = defaultdict(float), defaultdict(int)
        all_probs, all_labels, all_object_names = [], [], []
        trial_group_logits = defaultdict(list)  # trial_id: list of {"logit", "is_target"}
        for batch in tqdm_bar:
            val_losses, tmp_metrics, tmp_counters, probs, labels = self.val_step(batch, n_counter)
            tqdm_bar.set_description("Loss: {:.3f}".format(val_losses["total"]))
            for k, v in val_losses.items():
                val_log[k] += v
            for k in tmp_metrics.keys():
                val_metrics[k] += tmp_metrics[k]
                val_counters[k] += tmp_counters[k]
            if self.cfg.model_name == "infer":
                all_probs.append(probs)
                all_labels.append(labels)
                all_object_names.extend(batch["object"])

            for batch_idx in range(len(batch["path"])):
                trial_id = batch["trial_id"][batch_idx]
                object_name = batch["object"][batch_idx]
                is_target = object_name in trial_id  
                trial_group_logits[trial_id].append({
                    "logit": probs[batch_idx].item(),  
                    "is_target": is_target,
                    "object": object_name
                })

        if self.cfg.model_name == "infer":
            # Flatten the lists first
            all_probs_flat = torch.cat(all_probs).cpu().flatten()
            all_labels_flat = torch.cat(all_labels).cpu().flatten()
            
            # Compute per-object metrics using flattened data
            object_metrics = self.compute_per_object_metrics_dataset(all_probs_flat, all_labels_flat, all_object_names)
            
            # Extract per-object metrics plot for wandb before updating val_log
            per_object_plot = object_metrics.pop('per_object_metrics_plot', None)


            metrics = self.compute_classification_metrics(y_true=all_labels_flat, y_prob=all_probs_flat)
            
            ece, accs, probs, bins = self.generator.compute_ece(all_probs_flat, all_labels_flat)
            ece_hist = self.generator.plot_ece_histogram(accs, probs, bins, is_log_local=False)
            val_log["VAL_ece"] = ece

            thresold_plot = self.sweep_threshold(all_probs_flat, all_labels_flat)

            top1_acc, top3_acc = self.eval_trial_accuracy_by_ranking(trial_group_logits)
            val_log["trial_top1"] = top1_acc
            val_log["trial_top3"] = top3_acc

        val_log = {(f"VAL_{k}" if k not in ["VAL_ece", "trial_top1", "trial_top3"] else k): 
                (v / len(self.val_loader) if k not in ["VAL_ece", "trial_top1", "trial_top3"] else v)
                for k, v in val_log.items()}
        val_log["epoch"] = epoch
        for k in val_metrics.keys():
            val_log[f"VAL_{k}"] = val_metrics[k] / (val_counters[k])
        if self.cfg.model_name == "infer":
            for k in metrics.keys():
                val_log[f"VAL_{k}"] = metrics[k]
        
        if has_figure:
            # Create list of figures for wandb
            figures = [ece_hist, thresold_plot]
            if per_object_plot is not None:
                figures.append(per_object_plot)
            return val_log, figures
        else:
            return val_log
        

    
    def test_step(self, batch, n_counter):
        with torch.no_grad():
            test_metrics, test_counters = {}, {}
            wandb_losses, tmp_metrics, tmp_counters, probs, labels = self.compute_metrics(batch, n_counter)
            if self.cfg.model_name == "infer":
                test_metrics.update(tmp_metrics)
                test_counters.update(tmp_counters)

        return wandb_losses, test_metrics, test_counters, probs, labels