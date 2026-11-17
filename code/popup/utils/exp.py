"""
Builds the experiment config from a project config (where the data and the
experiments live) and a scenario (what to train on and how).
"""
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Union

import tomlkit


@dataclass
class ExperimentConfig:
    # EXPERIMENT
    exp_root: Path
    exp_name: str
    exp_folder: Path = field(init=False)
    checkpoints_folder: Path = field(init=False)
    exp_time: str = field(init=False)

    # DATASET
    datasets: List = field(default_factory=lambda: ["grab", "hog"])
    grab_path: Path = None
    hog_path: Path = None
    workers: int = 0  # the datasets are held in memory, so worker processes only add start-up time

    # checkpoint to resume training from, or to evaluate
    epoch: int = 0
    checkpoint_path: Path = None

    # DATA SPLIT
    split: Dict = field(default_factory=dict)

    # TRAINING
    batch_size: int = 12
    epochs: int = 100
    lr: float = 1e-5
    weight_decay: float = 1e-4
    lr_scheduler: str = ""
    lr_scheduler_params: Dict = field(default_factory=dict)

    # LOSS
    loss_weights: Dict = None

    def __post_init__(self):
        self.exp_folder = self.exp_root / self.exp_name
        self.checkpoints_folder = self.exp_folder / "checkpoints"
        self.exp_time = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")

        # the scenario lists subjects by number; the data folders are named s1, s2, ...
        self.split = dict(self.split)
        for k in ["train_grab_subjects", "val_grab_subjects", "train_hog_subjects", "val_hog_subjects"]:
            self.split[k] = [f"s{s}" for s in self.split.get(k, [])]
        for k in ["train_grab_objects", "val_grab_objects", "train_hog_objects", "val_hog_objects"]:
            self.split[k] = self.split.get(k, [])


def split_epoch(value: str):
    """'<name or path>:<epoch>' -> (name or path, epoch); no ':<number>' suffix -> (value, None).

    Only a trailing ':<number>' counts, so a Windows path like E:\\runs\\epoch_0119.tar stays whole.
    """
    match = re.fullmatch(r"(.*):(-?\d+)", value)
    if match is None:
        return value, None
    return match.group(1), int(match.group(2))


def init_experiment(args, train=True):
    # Load directories from the project config
    # unwrap: plain python values, so no tomlkit object ends up in a checkpoint
    project_config = tomlkit.parse(args.project_config.read_text()).unwrap()
    EXP_ROOT = Path(project_config.get("EXP_ROOT", "./experiments"))
    GRAB_PATH = Path(project_config.get("GRAB_PATH", ""))
    HOG_PATH = Path(project_config.get("HOG_PATH", ""))

    # Load training scenario
    scenario = tomlkit.parse(args.scenario.read_text()).unwrap()

    # Determine experiment type
    checkpoint_path, epoch = None, 0
    if args.experiment_prefix is not None:
        exp_prefix, epoch = split_epoch(args.experiment_prefix)
        exp_name = get_experiment_by_prefix(EXP_ROOT, exp_prefix)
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
        exp_name = f"{get_next_experiment_number(EXP_ROOT):04d}_{args.exp_name}"
    else:
        raise NotImplementedError("Can't start experiment with the given config.")

    exp_config = ExperimentConfig(
        # EXPERIMENT
        exp_root=EXP_ROOT,
        exp_name=exp_name,
        checkpoint_path=checkpoint_path,
        # DATASET
        grab_path=GRAB_PATH,
        hog_path=HOG_PATH,
        workers=args.workers if args.workers is not None else scenario.get("workers", 0),
        datasets=scenario.get("datasets", ["grab", "hog"]),
        split=scenario.get("split", {}),
        # TRAINING
        epoch=epoch,
        epochs=scenario.get("epochs", 100),
        batch_size=args.batch_size if args.batch_size is not None else scenario.get("batch_size", 12),
        lr=args.lr if train and args.lr is not None else scenario.get("lr", 1e-5),
        weight_decay=scenario.get("weight_decay", 1e-4),
        lr_scheduler=scenario.get("lr_scheduler", ""),
        lr_scheduler_params=scenario.get("lr_scheduler_params", dict()),
        # LOSS
        loss_weights=scenario.get("loss_weights", None),
    )

    # get checkpoint path for resume
    if args.experiment_prefix is not None and epoch != 0:
        exp_config.checkpoint_path = get_checkpoint_path(exp_config.checkpoints_folder, exp_config.epoch)

        # Folder with experiment is there, but there are no checkpoints
        if exp_config.checkpoint_path is None:
            exp_config.epoch = 0

    # determining epoch number
    if exp_config.epoch == -1:
        exp_config.epoch = int(exp_config.checkpoint_path.stem.split("_")[1])

    # set up logging; force, since a logging.info call above may already have sent it to stderr
    exp_config.exp_folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=str(exp_config.exp_folder / "log"), level=logging.INFO, filemode='a+',
        format='%(asctime)s %(levelname)s:%(message)s', datefmt='%Y-%m-%d %H:%M:%S', force=True
    )

    if train and not args.no_wandb:
        init_wandb(exp_config, project_config.get("WANDB_PROJECT"), project_config.get("WANDB_ENTITY"))

    return exp_config


def init_wandb(exp_config, project, entity):
    """Starts the wandb run, trying the "fork" start method first and then "thread"."""
    import wandb

    for _try, init_method in enumerate(["fork", "thread"]):
        try:
            logging.info(f"Trying to initialize WANDB try {_try}")
            wandb.init(
                project=project, entity=entity, name=exp_config.exp_name,
                dir=str(exp_config.exp_folder), resume=True,
                settings=wandb.Settings(start_method=init_method)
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
    else:
        if len(exps) == 0:
            logging.info(f"No experiments found for prefix {prefix}")
        else:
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
    # only numbered folders count; "????_*" alone would also match e.g. full_dual_within
    exps = sorted(p for p in exp_root.glob("????_*") if p.name[:4].isdigit())
    if len(exps) == 0:
        exp_number = 0
    else:
        exp_number = int(exps[-1].name[:4]) + 1

    return exp_number
