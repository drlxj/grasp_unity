import argparse
import logging
import os
import shutil
from pathlib import Path

import torch

from popup.core.trainer import Trainer
from popup.data.dataset import build_dataset
from popup.utils.exp import init_experiment


def main(cfg, variant="dual"):
    # dual: hand + object branches with fusion head (popup/models/object_popup.py)
    # single: one MLP on concatenated hand + object features (popup/models/object_popup_single_branch.py)
    if variant == "single":
        from popup.models.object_popup_single_branch import InferenceNet
    else:
        from popup.models.object_popup import InferenceNet

    # environment setup
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    torch.multiprocessing.set_sharing_strategy('file_system')

    # save this file
    script_path = Path(os.path.abspath(__file__))
    shutil.copy(str(script_path), str(cfg.exp_folder / script_path.name))

    train_dataset = build_dataset(cfg, "train")
    val_dataset = build_dataset(cfg, "val")
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=cfg.batch_size, num_workers=cfg.workers, shuffle=True
    )
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=cfg.batch_size, num_workers=cfg.workers, shuffle=True
    )
    logging.info(f"Train data length: {len(train_dataset)}")
    logging.info(f"Val data length: {len(val_dataset)}")

    network = InferenceNet()
    logging.info(f"{variant} model, {sum(p.numel() for p in network.parameters())} trainable parameters")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    trainer = Trainer(network, device, train_dataloader, val_dataloader, cfg)
    trainer.train_model(cfg.epochs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Train the model")

    parser.add_argument("scenario", type=Path)

    parser.add_argument("-b", "--batch-size", type=int)
    parser.add_argument("-c", "--project-config", type=Path, default="configs/hands.toml")
    parser.add_argument("-w", "--workers", type=int)
    parser.add_argument("-lr", type=float)
    parser.add_argument("-nowb", "--no-wandb", action="store_true",
                        help="Don't use wandb to log statistics.")
    parser.add_argument("--variant", choices=["dual", "single"], default="dual",
                        help="Model architecture: dual-branch (default) or single-branch.")

    resume = parser.add_mutually_exclusive_group(required=True)
    resume.add_argument("-ep", "--experiment-prefix", type=str,
                        help="Prefix of the experiment to continue with the desired start epoch "
                             "in format <prefix>:<epoch>. Epoch==-1 corresponds to the latest available epoch."
                             "No epoch corresponds to starting from scratch.")
    resume.add_argument("-rc", "--resume-checkpoint", type=str,
                       help="Absolute path to the checkpoint to continue with the desired start epoch "
                            "in format <path>:<epoch>. No epoch corresponds to epoch 0.")

    arguments = parser.parse_args()
    config = init_experiment(arguments, train=True)
    main(config, arguments.variant)
