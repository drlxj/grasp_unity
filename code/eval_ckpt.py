"""Evaluate a trained checkpoint on the validation split of a scenario (no training step)."""
import argparse
import json
import logging
from pathlib import Path

import torch

from matplotlib import pyplot as plt

from popup.core.evaluation import evaluate
from popup.core.losses import GraspLoss
from popup.data.dataset import InferDataset
from popup.utils.exp import init_experiment


def main(cfg, variant, output):
    torch.backends.cudnn.enabled = True
    torch.multiprocessing.set_sharing_strategy('file_system')

    if variant == "single":
        from popup.models.object_popup_single_branch import InferenceNet
    else:
        from popup.models.object_popup import InferenceNet

    # validation datasets only, built exactly as in train.py
    val_datasets = []
    for dataset in cfg.datasets:
        dataset_path = cfg.grab_path if dataset == "grab" else cfg.hog_path
        val_datasets.append(InferDataset(
            cfg, dataset_path, objects=cfg.split[f"val_{dataset}_objects"], subjects=cfg.split[f"val_{dataset}_subjects"],
            actions=cfg.split["val_actions"], data_mode="val", dataset=dataset
        ))
        logging.info(f"Loaded {dataset} val with {len(val_datasets[-1])}")
    val_dataset = torch.utils.data.ConcatDataset(val_datasets)
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=cfg.batch_size, num_workers=cfg.workers, shuffle=False
    )
    print(f"Val data length: {len(val_dataset)}")

    network = InferenceNet(**cfg.model_params)
    checkpoint = torch.load(cfg.checkpoint_path, map_location="cpu")
    network.load_state_dict(checkpoint["model_state_dict"])  # strict: fails if variant does not match

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    val_log, figures = evaluate(network.to(device), val_dataloader, device, GraspLoss(cfg.loss_weights))
    val_log["epoch"] = checkpoint["epoch"]

    figures_folder = cfg.exp_folder / "visualization" / "calibration"
    figures_folder.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(figures_folder / f"{name}.png", dpi=300)
        plt.close(fig)
    print(f"Figures saved in {figures_folder}")

    val_log = {k: float(v) for k, v in val_log.items()}
    for k in ["VAL_Accuracy", "VAL_Precision", "VAL_Recall", "VAL_F1-Score", "VAL_ece", "VAL_AUC-ROC"]:
        print(f"{k:>16}: {val_log[k]:.4f}")
    if output is not None:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(val_log, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Evaluate a checkpoint")
    parser.add_argument("scenario", type=Path)
    parser.add_argument("checkpoint", type=str, help="Path to epoch_XXXX.tar")
    parser.add_argument("--variant", choices=["dual", "single"], required=True,
                        help="Model architecture the checkpoint was trained with.")
    parser.add_argument("-c", "--project-config", type=Path, default="configs/hands.toml")
    parser.add_argument("-b", "--batch-size", type=int, default=64)
    parser.add_argument("-w", "--workers", type=int)
    parser.add_argument("-o", "--output", type=str, help="Optional json file to write all metrics to.")

    arguments = parser.parse_args()
    # reuse init_experiment to build the config; it creates a scratch folder ./experiments/<n>_eval_<ckpt name>
    arguments.experiment_prefix = None
    arguments.resume_checkpoint = arguments.checkpoint
    arguments.exp_name = "eval_" + Path(arguments.checkpoint).parent.name
    arguments.lr = None
    arguments.no_wandb = True
    config = init_experiment(arguments, train=False)
    main(config, arguments.variant, arguments.output)
