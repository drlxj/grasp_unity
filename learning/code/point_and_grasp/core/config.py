"""
Builds the experiment config from configs/config.toml and CLI arguments.
"""
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Union

import tomlkit

CODE_DIR = Path(__file__).resolve().parents[2]


@dataclass
class ExperimentConfig:
    # EXPERIMENT
    exp_root: Path
    exp_name: str
    exp_folder: Path = field(init=False)
    checkpoints_folder: Path = field(init=False)
    exp_time: str = field(init=False)

    # DATASET
    datasets: List = field(default_factory=lambda: ["org"])
    org_data_path: Path = None
    grab_path: Path = None
    workers: int = 0  # datasets are held in memory, so worker processes only add start-up overhead

    # checkpoint to resume training from, or to evaluate
    epoch: int = 0
    checkpoint_path: Path = None

    # DATA SPLIT
    split_name: str = "within_subject"
    split: Dict = field(default_factory=dict)

    # TRAINING
    batch_size: int = 64
    epochs: int = 120
    lr: float = 1e-3
    weight_decay: float = 1e-4
    lr_step_size: int = 10
    lr_gamma: float = 0.5

    # LOSS
    loss_weights: Dict = field(default_factory=lambda: {"obj_logit": 1.0, "regular": 0.001})

    def __post_init__(self):
        self.exp_folder = self.exp_root / self.exp_name
        self.checkpoints_folder = self.exp_folder / "checkpoints"
        self.exp_time = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

        # the config lists subjects by number; the data folders are named s1, s2, ...
        self.split = dict(self.split)
        for k in ["train_grab_subjects", "val_grab_subjects", "train_org_subjects", "val_org_subjects"]:
            self.split[k] = [f"s{s}" for s in self.split.get(k, [])]
        for k in ["train_grab_objects", "val_grab_objects", "train_org_objects", "val_org_objects"]:
            self.split[k] = self.split.get(k, [])


def resolve_path(value: str):
    """A path of config.toml: a relative one is relative to learning/code/, wherever the script is run from."""
    return CODE_DIR / value if value else Path(value)


def split_epoch(value: str):
    """'<name or path>:<epoch>' -> (name or path, epoch); no ':<number>' suffix -> (value, None).

    Only a trailing ':<number>' counts, so a Windows path like E:\\runs\\epoch_0119.tar stays whole.
    """
    match = re.fullmatch(r"(.*):(-?\d+)", value)
    if match is None:
        return value, None
    return match.group(1), int(match.group(2))


def init_experiment(args, train=True):
    # unwrap: plain python values, so no tomlkit object ends up in a checkpoint
    raw_cfg = tomlkit.parse(Path(args.config).read_text()).unwrap()
    paths_cfg = raw_cfg.get("paths", {})
    wandb_cfg = raw_cfg.get("wandb", {})
    train_cfg = raw_cfg.get("training", {})
    loss_weights = raw_cfg.get("loss_weights", {"obj_logit": 1.0, "regular": 0.001})
    splits = raw_cfg.get("splits", {})

    if args.split not in splits:
        available = ", ".join(sorted(splits))
        raise ValueError(f"Unknown split '{args.split}'. Available splits: {available}")
    split_cfg = dict(splits[args.split])
    datasets = split_cfg.pop("datasets", ["org"])

    exp_root = resolve_path(paths_cfg.get("EXP_ROOT", "./experiments"))
    org_data_path = resolve_path(paths_cfg.get("ORG_DATA_PATH", ""))
    grab_path = resolve_path(paths_cfg.get("GRAB_PATH", ""))

    # Determine experiment type
    checkpoint_path, epoch = None, 0
    if args.experiment_prefix is not None:
        exp_prefix, epoch = split_epoch(args.experiment_prefix)
        exp_name = get_experiment_by_prefix(exp_root, exp_prefix)
        if epoch is None:
            if exp_name is not None:
                # the experiment exists, resume from its latest checkpoint
                epoch = -1
            else:
                # start new experiment from scratch
                epoch = 0
                exp_name = exp_prefix
    elif args.resume_checkpoint is not None:
        # start new experiment from existing checkpoint
        checkpoint_path, epoch = split_epoch(args.resume_checkpoint)
        epoch = 0 if epoch is None else epoch
        exp_name = f"{get_next_experiment_number(exp_root):04d}_{args.exp_name}"
    else:
        raise NotImplementedError("Can't start experiment with the given config.")

    epochs_override = getattr(args, "epochs", None)
    exp_config = ExperimentConfig(
        # EXPERIMENT
        exp_root=exp_root,
        exp_name=exp_name,
        checkpoint_path=checkpoint_path,
        # DATASET
        org_data_path=org_data_path,
        grab_path=grab_path,
        workers=args.workers if args.workers is not None else 0,
        datasets=datasets,
        split_name=args.split,
        split=split_cfg,
        # TRAINING
        epoch=epoch,
        epochs=epochs_override if epochs_override is not None else train_cfg.get("epochs", 120),
        batch_size=args.batch_size if args.batch_size is not None else train_cfg.get("batch_size", 64),
        lr=args.lr if train and args.lr is not None else train_cfg.get("lr", 1e-3),
        weight_decay=train_cfg.get("weight_decay", 1e-4),
        lr_step_size=train_cfg.get("lr_step_size", 10),
        lr_gamma=train_cfg.get("lr_gamma", 0.5),
        # LOSS
        loss_weights=loss_weights,
    )

    # get checkpoint path for resume
    if args.experiment_prefix is not None and epoch != 0:
        exp_config.checkpoint_path = get_checkpoint_path(exp_config.checkpoints_folder, exp_config.epoch)
        if exp_config.checkpoint_path is None:
            exp_config.epoch = 0

    # determining epoch number
    if exp_config.epoch == -1:
        exp_config.epoch = int(exp_config.checkpoint_path.stem.split("_")[1])

    # set up logging; force, since a logging.info call above may already have sent it to stderr
    exp_config.exp_folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=str(exp_config.exp_folder / "log"),
        level=logging.INFO,
        filemode="a+",
        format="%(asctime)s %(levelname)s:%(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )

    if train and not args.no_wandb:
        init_wandb(exp_config, wandb_cfg.get("project"), wandb_cfg.get("entity"))

    return exp_config


def init_wandb(exp_config, project, entity):
    """Starts the wandb run (tries thread first on Windows, fork then thread elsewhere)."""
    import sys
    import wandb

    methods = ["thread"] if sys.platform == "win32" else ["fork", "thread"]
    for _try, init_method in enumerate(methods):
        try:
            logging.info(f"Trying to initialize WANDB try {_try}")
            wandb.init(
                project=project,
                entity=entity or None,
                name=exp_config.exp_name,
                dir=str(exp_config.exp_folder),
                resume="allow",
                settings=wandb.Settings(start_method=init_method),
            )
            logging.info("Initialized WANDB")
            return
        except Exception as exc:
            logging.error(f"Exception {exc}")
            time.sleep(10)
    raise RuntimeError("Unable to initialize WANDB")


def get_experiment_by_prefix(exp_root: Union[Path, str], prefix: str):
    exp_root = Path(exp_root)
    exps = list(exp_root.glob(f"{prefix}*"))
    if len(exps) == 1:
        return exps[0].name
    if len(exps) == 0:
        logging.info(f"No experiments found for prefix {prefix}")
        return None
    raise RuntimeError(f"Found {len(exps)} experiments for prefix {prefix}")


def get_checkpoint_path(checkpoints_folder: Path, epoch: int):
    if epoch == -1:
        all_checkpoints = sorted(checkpoints_folder.glob("epoch_????.tar"))
        if len(all_checkpoints) > 0:
            checkpoint_path = all_checkpoints[-1]
        else:
            logging.info(f"No checkpoint for {checkpoints_folder}, epoch = {epoch}")
            checkpoint_path = None
    else:
        checkpoint_path = checkpoints_folder / f"epoch_{epoch:04d}.tar"
        if not checkpoint_path.is_file():
            logging.info(f"No checkpoint for {checkpoints_folder}, epoch = {epoch}")
            checkpoint_path = None

    return checkpoint_path


def get_next_experiment_number(exp_root: Union[Path, str]):
    # naming pattern: {number:04d}_{name:s}
    exp_root = Path(exp_root)
    exps = sorted(p for p in exp_root.glob("????_*") if p.name[:4].isdigit())
    if len(exps) == 0:
        return 0
    return int(exps[-1].name[:4]) + 1
