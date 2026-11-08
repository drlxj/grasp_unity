import argparse
import logging
import os
import shutil
import logging
from pathlib import Path

import numpy as np
import torch

from popup.core.trainer import Trainer
from popup.core.generator import Generator
from popup.data.dataset import InferDataset
from popup.utils.exp import init_experiment


def main(cfg, variant="dual"):
    # dual: hand + object branches with fusion head (popup/models/object_popup.py)
    # single: one MLP on concatenated hand + object features (popup/models/object_popup_single_branch.py)
    if variant == "single":
        from popup.models.object_popup_single_branch import InferenceNet, GrabNet
    else:
        from popup.models.object_popup import InferenceNet, GrabNet

    # environment setup
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    torch.multiprocessing.set_sharing_strategy('file_system')

    # save this file
    script_path = Path(os.path.abspath(__file__))
    shutil.copy(str(script_path), str(cfg.exp_folder / script_path.name))

    # load datasets
    train_datasets, val_datasets = [], []
    for dataset in cfg.datasets:
        if dataset == "grab" or dataset== "hog":
            dataset_path = cfg.grab_path if dataset == "grab" else cfg.hog_path
            # train_ds = InferDataset(
            #     cfg, dataset_path, objects=cfg.split[f"train_{dataset}_objects"], subjects=cfg.split[f"train_{dataset}_subjects"],
            #     actions=cfg.split["train_actions"], data_mode="train"
            # )
            train_ds = InferDataset(
                cfg, dataset_path, objects=cfg.split[f"train_{dataset}_objects"], subjects=cfg.split[f"train_{dataset}_subjects"],
                actions=cfg.split["train_actions"], data_mode="train", dataset=dataset
            )
            if dataset == "grab":
                train_datasets.extend([train_ds])
            else:
                train_datasets.extend([train_ds] )
            val_datasets.append(InferDataset(
                cfg, dataset_path, objects=cfg.split[f"val_{dataset}_objects"], subjects=cfg.split[f"val_{dataset}_subjects"],
                actions=cfg.split["val_actions"], data_mode="val", dataset=dataset
            ))
        logging.info(f"Loaded {dataset} with {len(train_datasets[-1])} / {len(val_datasets[-1])}")

    train_dataset = torch.utils.data.ConcatDataset(train_datasets)
    val_dataset = torch.utils.data.ConcatDataset(val_datasets)

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=cfg.batch_size, num_workers=cfg.workers, shuffle=True
    )

    val_dataloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=cfg.batch_size, num_workers=cfg.workers, shuffle=True
    )

    logging.info(f"Train data length: {len(train_dataset)}")
    logging.info(f"Val data length: {len(val_dataset)}")

    if cfg.model_name == "infer":
        network = InferenceNet(**cfg.model_params)
    elif cfg.model_name == "pos":
        # network = GrabNet()
        network = InferenceNet(**cfg.model_params)
    else:
        raise RuntimeError(f"Unknown model {cfg.model_name}")

    generator = Generator(torch.device("cuda:0"), cfg)
    trainer = Trainer(
        network, torch.device("cuda:0"), train_dataloader, val_dataloader, cfg,
        generator=generator
    )
    trainer.train_model(cfg.epochs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Train the model")

    parser.add_argument("scenario", type=Path)

    parser.add_argument("-b", "--batch-size", type=int)
    parser.add_argument("-c", "--project-config", type=Path, default="./project_config.toml")
    parser.add_argument("-w", "--workers", type=int)
    parser.add_argument("-lr", type=float)
    parser.add_argument("-nowb", "--no-wandb", action="store_true",
                        help="Don't use wandb to log statistics.")
    parser.add_argument("--variant", choices=["dual", "single"], default="dual",
                        help="Model architecture: dual-branch (default) or single-branch.")

    resume = parser.add_mutually_exclusive_group(required=True)
    resume.add_argument("-ep", "--experiment-prefix", type=str,
                        help="Prefix of the experiment to continue with the desired start epoch "
                             "in format <prefix>:<epoch>. Epoch==-1 corresponds to the lates availible epoch."
                             "No epoch corresponds to starting from scratch.")
    resume.add_argument("-rc", "--resume-checkpoint", type=str,
                       help="Absolute path to the checkpoint to continue with the desired start epoch "
                            "in format <path>:<epoch>.")

    arguments = parser.parse_args()
    config = init_experiment(arguments, train=True)
    main(config, arguments.variant)
