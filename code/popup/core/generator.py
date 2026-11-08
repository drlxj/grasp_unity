from collections import defaultdict
import logging
from pathlib import Path
import time

from matplotlib import pyplot as plt
import numpy as np
import torch
from tqdm import tqdm
import trimesh
from torch.nn import functional as F

from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from popup.utils.parallel_map import parallel_map
from popup.utils.visualization import visualize_scene

import os 
os.environ['DISPLAY'] = 'localhost:10.0'


class Generator:
    def __init__(self, device, cfg):
        self.device = device

        self.cfg = cfg

        self.objname2classid = cfg.objname2classid
        self.classid2objname = {v: k for k, v in self.objname2classid.items()}
        self.n_onehot_classes = len(self.classid2objname)
        # self.mesh_cache = self.get_cached_mesh()


    @staticmethod
    def load_checkpoint(network, checkpoint_path):
        logging.info(f'Loaded checkpoint from: {checkpoint_path}')
        checkpoint = torch.load(checkpoint_path)
        network.load_state_dict(checkpoint['model_state_dict'])
        return network

    # def get_mesh_from_predictions_wrapper(self, batch, output):
    #     return self.get_mesh_from_predictions(
    #         output, preprocess_scale=batch["preprocess_scale"], obj_class=batch["obj_class"],
    #         cfg=self.cfg, 
    #     )

    # @staticmethod
    # def get_mesh_from_predictions(
    #     output, obj_class, cfg,
    # ):
    #     # legacy, equal to 1 for GRAB and BEHAVE
    #     pred_class_scores = None

    #     if cfg.model_name == "infer":
    #         obj_mesh_path = Path(output["path"]) / "object.ply"
    #         input_mesh = trimesh.load_mesh(obj_mesh_path)

    #         predicted_mesh = input_mesh.copy()
    #         predicted_mesh.apply_translation(output["obj_translation"])

    #         gt_mesh = input_mesh.copy()
    #         gt_mesh.apply_translation(output["gt_obj_translation"])
    #         gt_mesh.export(str(Path(output["path"]) / "gt_object.ply"))

    #         pred_class_scores = output["obj_logit"].clone()
    #     else:
    #         raise RuntimeError(f"Unknown model name {cfg.model_name}")

    #     return predicted_mesh, pred_class_scores

    def get_outputs(self, inputs, network, n_counter=1):
        # n_counter = 1 for training, 20 for evaluation
        if self.cfg.model_name == "infer":
            output = network(inputs, mode="infer", n_counter=n_counter)

        elif self.cfg.model_name == "pos":
            # output = network(inputs, mode="pos")
            output = network.sample_poses(inputs["obj_bps_wo_trans"][:, ::4], inputs['sbj_feats'][:, 3:])

            counter_sbj_feats = inputs['sbj_feats'].unsqueeze(1).repeat(1, n_counter, 1)
            counter_output = network.sample_poses(inputs["counter_obj_bps_wo_trans"].view(-1, 4096)[:, ::4], 
                                                  counter_sbj_feats.view(-1, 63)[:, 3:])
            output['counter_obj_translation'] = counter_output['obj_translation'].view(-1, n_counter, 3)

        return output
        
    def compute_ece(self, probs, labels, n_bins=10):
        bins = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bins[:-1]
        bin_uppers = bins[1:]

        ece = 0.0
        accuracies = []
        confidences = []

        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (probs >= bin_lower) & (probs < bin_upper)
            prop_in_bin = in_bin.float().mean().item()

            if prop_in_bin > 0:
                accuracy_in_bin = labels[in_bin].float().mean().item()
                avg_confidence_in_bin = probs[in_bin].mean().item()

                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
                accuracies.append(accuracy_in_bin)
                confidences.append(avg_confidence_in_bin)
            else:
                accuracies.append(0)
                confidences.append(0)

        return ece, accuracies, confidences, bins
    
    def plot_ece_histogram(self, accs, probs, bins, fpath=None, is_log_local=False):
        fig_path = fpath if fpath is not None else self.cfg.exp_folder / "visualization" / "calibration"
        fig_path.mkdir(parents=True, exist_ok=True)

        bin_centers = 0.5 * (bins[:-1] + bins[1:])

        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111)
        plt.bar(
            bin_centers,
            accs,
            width=0.1,
            edgecolor="black",
            alpha=0.7,
            label="Accuracy",
        )
        plt.plot(
            bin_centers,
            probs,
            marker="o",
            linestyle="-",
            color="red",
            label="Confidence",
        )

        plt.xlabel("Confidence")
        plt.ylabel("Accuracy")
        plt.grid(True)

        plt.tight_layout()
        ax.set_aspect("equal")
        if is_log_local:
            plt.savefig(
                fpath / "ece_histogram.png",
                dpi=300,
            )
            plt.close(fig)
        else:
            return fig

    def compute_metrics(self, batch, output):
        translation_error = F.mse_loss(output["obj_translation"], batch.get("obj_translation").to(self.device))

        if self.cfg.model_name == "infer":
            obj_logit = output["obj_logit"] # (bs, 1)
            counter_obj_logit = output["counter_obj_logit"] # (bs, n_counter)
            comparison_obj_logit = torch.cat([obj_logit, counter_obj_logit], dim=1) # (bs, n_counter+1)

            # Compute predictions and class_accuracy in a vectorized way
            predicted_class_ids = torch.argmax(comparison_obj_logit, dim=1)  # (bs,)
            class_accuracy = (predicted_class_ids == 0).float().sum().item()  # Fraction of correct predictions

            tmp_metrics = {"translation_error": translation_error, "class_accuracy": class_accuracy}
            tmp_counters = {"translation_error": 1, "class_accuracy": len(batch["path"])}
        elif self.cfg.model_name == "pos":
            tmp_metrics = {"translation_error": translation_error}
            tmp_counters = {"translation_error": 1}


        return tmp_metrics, tmp_counters
    
    def evaluate_model(self, y_true, y_prob, threshold=0.5):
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
        acc = (y_true == y_pred).sum() / len(y_true)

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
            "Confusion Matrix": cm,
            "Low Confidence on Positives (<0.7)": pct_low_conf_pos,
            "High Confidence on Negatives (>0.5)": pct_high_conf_neg,
            "Accuracy": acc,
        }
        
        return metrics

    def evaluate(self, network, gen_dataloader, dataset_name, is_visualize=False):
        print(f"Saved in {self.cfg.exp_folder} ===================")
        n_counter = 11
        test_metrics, test_counters = defaultdict(float), defaultdict(int)
        all_probs, all_labels = [], []
        for batch in tqdm(gen_dataloader, total=len(gen_dataloader)-1, ncols=80):
            # GET OUTPUTS
            with torch.no_grad():
                input = network.get_inputs(batch, self.device, n_counter)
                output = self.get_outputs(input, network, n_counter) 

                if self.cfg.model_name == "infer":
                    probs = output["obj_logit"]
                    labels = input["label"].unsqueeze(1) if input["label"].dim() == 1 else input["label"]
                    all_probs.extend(probs)
                    all_labels.extend(labels)
            
            if is_visualize:
                self.visualize_predictions(batch, input, output, dataset_name)
        if self.cfg.model_name == "infer":
            all_probs = torch.cat(all_probs).cpu().flatten()
            all_labels = torch.cat(all_labels).cpu().flatten()
            ece, accuracies, confidences, bins= self.compute_ece(all_probs, all_labels)
            self.plot_ece_histogram(accuracies, confidences, bins, fpath=Path(self.cfg.exp_folder), is_log_local=True)
            metrics = self.evaluate_model(y_true=all_labels, y_prob=all_probs)
            print(metrics)

            # plot histogram for all_probs
            plt.figure(figsize=(10, 6))
            plt.hist(all_probs[all_labels == 1], bins=50, alpha=0.5, density=True, label='Positive')
            plt.hist(all_probs[all_labels == 0], bins=50, alpha=0.5, density=True, label='Negative')
            plt.xlabel("Compatibility Score")
            plt.ylabel("Density")
            plt.title("Model Output Distribution")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            # plt.savefig(f"{self.cfg.exp_folder}/model_output_dist.png", dpi=300)
            plt.savefig(f"model_output_dist.png", dpi=300)
            

        # Print results
        print(f"Results for {dataset_name} ===================")
        # print(f"\t{'ECE':<25}{ece:.10f}")
        for k in test_metrics:
            print(f"\t{k:<25}{test_metrics[k] / test_counters[k]:.10f}")

    def visualize_predictions(self, batch, inputs, output, dataset_name):
        created_dirs = set()

        # pre-store batch length
        B = len(batch["path"])

        vis_folder = self.cfg.exp_folder / "visualization" 
        vis_folder_TP = self.cfg.exp_folder / "visualization" / "TP"
        vis_folder_FP = self.cfg.exp_folder / "visualization" / "FP"
        vis_folder_TN = self.cfg.exp_folder / "visualization" / "TN"
        vis_folder_FN = self.cfg.exp_folder / "visualization" / "FN"

        # Create dirs only once
        for folder in [vis_folder_TP, vis_folder_TN, vis_folder_FP, vis_folder_FN]:
            if folder not in created_dirs:
                folder.mkdir(parents=True, exist_ok=True)
                created_dirs.add(folder)


        visualization_tasks = []
        for batch_idx in range(B):
            input_path = batch["path"][batch_idx].split("/")
            subject, obj_action, t_stamp = input_path[-4], input_path[-3], input_path[-2]

            hand_pts = batch["sbj_joint_pos"][batch_idx].reshape(-1, 3).detach().cpu().numpy()
            obj_name = batch["object"][batch_idx]
            obj_pcl = batch["obj_point_cloud"][batch_idx].detach().cpu().numpy()
            pred_probability = torch.sigmoid(output['obj_logit'][batch_idx]).item()
            gt_probability = batch["label"][batch_idx].item()
            
            # Create save path for visualization
            save_filename = f"{subject}_{obj_action}_{t_stamp}_gt_{gt_probability}_pred_{pred_probability:.2f}"
            if gt_probability == 1 and pred_probability > 0.5:
                vis_save_path = vis_folder_TP / f"{save_filename}.png"
            elif gt_probability == 1 and pred_probability <= 0.5:
                vis_save_path = vis_folder_FN / f"{save_filename}.png"
            elif gt_probability == 0 and pred_probability > 0.5:
                vis_save_path = vis_folder_FP / f"{save_filename}.png"
            else:
                vis_save_path = vis_folder_TN / f"{save_filename}.png"
            
            # Create task dictionary for parallel processing
            task = {
                'hand_pts': hand_pts,
                'obj_pcl': obj_pcl,
                'save_path': str(vis_save_path),
                'batch_path': batch['path'][batch_idx],
                'pred_probability': pred_probability,
                'gt_probability': gt_probability
            }
            visualization_tasks.append(task)
        
        
        start_time = time.time()
        results = parallel_map(visualization_tasks, worker=self.visualization_worker, 
                             use_kwargs=True, n_jobs=16, drop_none=True)
        end_time = time.time()
        
        # Print results summary
        successful = sum(1 for r in results if r is not None)
        failed = len(visualization_tasks) - successful
        total_time = end_time - start_time
        
        print(f"Visualization completed in {total_time:.2f} seconds:")
        print(f"  ✓ Successful: {successful}/{len(visualization_tasks)}")
        print(f"  ✗ Failed: {failed}/{len(visualization_tasks)}")
        print(f"  ⚡ Average time per task: {total_time/len(visualization_tasks):.2f} seconds")
        
        if failed > 0:
            print(f"  ⚠ {failed} tasks failed - check error messages above")

    def visualization_worker(self, **kwargs):
        """Worker function for parallel visualization processing"""
        try:
            hand_pts = kwargs['hand_pts']
            obj_pcl = kwargs['obj_pcl']
            save_path = kwargs['save_path']
            batch_path = kwargs['batch_path']
            pred_probability = kwargs['pred_probability']
            gt_probability = kwargs['gt_probability']
            
            print(f"Visualizing {batch_path} with probability {pred_probability:.2f}")
            
            # Visualize and save the scene
            visualize_scene(hand_pts, obj_pcl, np.zeros(3), 
                          save_path=save_path)
            
            return True
            
        except Exception as e:
            print(f"Error in visualization worker for {kwargs.get('batch_path', 'unknown')}: {e}")
            return None

    def generate(self, network, gen_dataloaders, is_visualize=False):
        network = network.to(self.device).eval()
        
        for dataset_name, gen_dataloader in gen_dataloaders:
            self.evaluate(network, gen_dataloader, dataset_name, is_visualize)


    # def visualize_predictions(self, batch, inputs, output, dataset_name):
    #     created_dirs = set()
    #     containment_tasks = []

    #     # pre-store batch length
    #     B = len(batch["path"])

    #     # prepare shared metadata for reuse
    #     counter_obj_names = inputs["counter_obj_name"]
    #     num_counters = inputs["counter_obj_pcl"].shape[1]

    #     for batch_idx in range(B):
    #         input_path = batch["path"][batch_idx].split("/")
    #         subject, obj_action, t_stamp = input_path[-4], input_path[-3], input_path[-2]

    #         vis_folder = self.cfg.exp_folder / "visualization" / str(self.cfg.epoch) / dataset_name / subject / obj_action
    #         save_folder = self.cfg.exp_folder / "new_dataset" / f"{dataset_name}_hands" / subject / obj_action

    #         # Create dirs only once
    #         for folder in [vis_folder, save_folder]:
    #             if folder not in created_dirs:
    #                 folder.mkdir(parents=True, exist_ok=True)
    #                 created_dirs.add(folder)

    #         sbj_pcl = trimesh.points.PointCloud(batch["sbj_point_cloud"][batch_idx])
    #         sbj_joints = trimesh.points.PointCloud(batch["sbj_joint_pos"][batch_idx].reshape(-1, 3))

    #         obj_name = batch["object"][batch_idx]
    #         obj_pcl = trimesh.points.PointCloud(batch["obj_point_cloud"][batch_idx])

    #         if self.cfg.model_name == "infer":
    #             pred_score = output["obj_logit"][batch_idx].item()
    #             posed_mesh_path = vis_folder / "posed_mesh" / f"{t_stamp}_{obj_name}_pred_{pred_score}.ply"
    #             gt_mesh_path = vis_folder / "posed_mesh" / f"{t_stamp}_gt_{obj_name}_pred_{pred_score}.ply"
    #         else:
    #             posed_mesh_path = vis_folder / "posed_mesh" / f"{t_stamp}_{obj_name}.ply"
    #             gt_mesh_path = vis_folder / "posed_mesh" / f"{t_stamp}_gt_{obj_name}.ply"
    #         posed_mesh_path.parent.mkdir(parents=True, exist_ok=True)

    #         # # PRED TRANSFORM
    #         # pred_transform = torch.eye(4)
    #         # pred_transform[:3, :3] = batch["obj_rotation"][batch_idx].T
    #         # pred_transform[:3, 3] = output["obj_translation"][batch_idx].cpu()
    #         # pred_mesh = self.mesh_cache[obj_name].copy()
    #         # pred_mesh.apply_transform(pred_transform)
    #         # pred_mesh.export(str(posed_mesh_path))

    #         # GT TRANSFORM
    #         gt_transform = torch.eye(4)
    #         gt_transform[:3, :3] = batch["obj_rotation"][batch_idx].T
    #         gt_transform[:3, 3] = inputs["obj_transl"][batch_idx].cpu()
    #         gt_mesh = self.mesh_cache[obj_name].copy()
    #         gt_mesh.apply_transform(gt_transform)
    #         gt_mesh.export(str(gt_mesh_path))  # Optional export

    #         sbj_mesh_path = vis_folder / "posed_mesh" / f"{t_stamp}_sbj_pcl.ply"
    #         sbj_mesh_path.parent.mkdir(parents=True, exist_ok=True)
    #         sbj_pcl.export(str(sbj_mesh_path))

    #         gt_path = save_folder / f"{t_stamp}"
    #         if gt_path not in created_dirs:
    #             gt_path.mkdir(parents=True, exist_ok=True)
    #             created_dirs.add(gt_path)

    #         np.savez(str(gt_path / "features.npz"),
    #                 pcl=batch["obj_point_cloud"][batch_idx].cpu(),
    #                 bps=batch["obj_bps_wo_trans"][batch_idx].cpu(),
    #                 obj_translation=batch["obj_translation"][batch_idx].cpu(),
    #                 subject_joints_pos_rel2wrist=batch["sbj_joint_pos"][batch_idx].cpu())

    #         if self.cfg.model_name == "infer":
    #             counter_pred_scores = output["counter_obj_logit"][batch_idx]

    #         for i in range(num_counters):
    #             counter_obj_name = counter_obj_names[batch_idx * num_counters + i]
    #             counter_obj_path = f"/work/luox4/grab/tools/object_meshes/contact_meshes_fixed/{counter_obj_name}.ply"

    #             counter_pred_transform = torch.eye(4)
    #             counter_pred_transform[:3, :3] = inputs["counter_obj_rotation"][batch_idx][i].T
    #             counter_pred_transform[:3, 3] = output["counter_obj_translation"][batch_idx, i].cpu()

    #             task = dict(
    #                 pcl_vertices=sbj_pcl.vertices,
    #                 mesh_path=counter_obj_path,
    #                 transform=counter_pred_transform.numpy(),
    #                 vis_folder=vis_folder,
    #                 t_stamp=t_stamp,
    #                 counter_obj_name=counter_obj_name,
    #                 gt_path=gt_path,
    #                 model_name=self.cfg.model_name,
    #                 pred_score=counter_pred_scores[i].item() if self.cfg.model_name == "infer" else None,
    #                 pcl=inputs["counter_obj_pcl"][batch_idx, i].cpu(),
    #                 bps=inputs["counter_obj_bps_wo_trans"][batch_idx, i].cpu(),
    #                 obj_translation=inputs["counter_obj_transl"][batch_idx, i].cpu(),
    #                 joint_pos=batch["sbj_joint_pos"][batch_idx].cpu(),
    #                 i=i
    #             )
    #             containment_tasks.append(task)

    #     parallel_map(containment_tasks, worker=self.containment_worker, use_kwargs=False, n_jobs=16, drop_none=True)

    def containment_worker(self, args):
        pcl_vertices = args["pcl_vertices"]
        mesh_path = args["mesh_path"]
        transform = args["transform"]
        vis_folder = args["vis_folder"]
        t_stamp = args["t_stamp"]
        counter_obj_name = args["counter_obj_name"]
        gt_path = args["gt_path"]
        model_name = args["model_name"]
        pred_score = args["pred_score"]
        pcl = args["pcl"]
        bps = args["bps"]
        obj_translation = args["obj_translation"]
        joint_pos = args["joint_pos"]
        i = args["i"]

        try:
            mesh = self.mesh_cache[counter_obj_name].copy()
            mesh.apply_transform(transform)
            in_mask = mesh.contains(pcl_vertices)
            if in_mask.sum() > 150:
                if model_name == "infer":
                    fname = f"{t_stamp}_counter_{counter_obj_name}_pred_{pred_score:.2f}.ply"
                else:
                    fname = f"{t_stamp}_counter_{counter_obj_name}.ply"
                mesh.export(vis_folder / "posed_mesh" / fname)
                np.savez(str(gt_path / f"features_counter_{counter_obj_name}_{i}.npz"),
                        pcl=pcl, bps=bps, obj_translation=obj_translation, subject_joints_pos_rel2wrist=joint_pos)
        except Exception as e:
            print(f"[Worker Error] {e} — {counter_obj_name}")
            return None
        return in_mask.sum()
