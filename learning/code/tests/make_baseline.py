"""Record model outputs and training traces for regression checks.

Run from code/:
    python tests/make_baseline.py -c configs/config.toml -o tests/baseline
    python tests/make_baseline.py -c configs/config.toml --data-path ../../dataset/preprocessed_dataset -o /tmp/check

Everything runs on the CPU with a fixed seed, so two runs give identical files
(check with tests/compare_baseline.py). Three parts:

1. checkpoints: each checkpoint's probability for every sample of the local
   dataset, and the metrics eval_ckpt.py reports on its split's val set.
2. synthetic_eval: evaluation.evaluate on made-up probabilities and labels with
   both classes.
3. training: two epochs of Trainer.train_model on a small subset, recording
   every step's losses and a hash of the saved checkpoints.
"""
import argparse
import hashlib
import json
import logging
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import sklearn
import tomlkit
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from point_and_grasp.core.config import init_experiment
from point_and_grasp.core.evaluation import evaluate
from point_and_grasp.core.trainer import Trainer
from point_and_grasp.data.dataset import InferDataset
from point_and_grasp.models import dual_branch, single_branch

DEVICE = torch.device("cpu")
VARIANTS = {"dual": dual_branch.InferenceNet, "single": single_branch.InferenceNet}


def read_experiments():
    """name -> (split, variant), taken from reproduce.sh so the two never disagree."""
    text = (CODE / "reproduce.sh").read_text()
    block = text.split('EXPERIMENTS="')[1].split('"')[0]
    experiments = {}
    for line in block.split():
        name, split, variant = line.split("|")
        experiments[name] = (split, variant)
    return experiments


def make_cfg(split, config_path, exp_name, checkpoint=None):
    # the checkpoint is set afterwards, so init_experiment never resolves or checks it
    args = argparse.Namespace(
        split=split,
        config=config_path,
        batch_size=64,
        workers=0,
        lr=None,
        epochs=None,
        no_wandb=True,
        experiment_prefix=None,
        resume_checkpoint="none",
        exp_name=exp_name,
    )
    cfg = init_experiment(args, train=False)
    cfg.checkpoint_path = checkpoint
    return cfg


def org_dataset(cfg, mode, subjects=None, objects=None):
    return InferDataset(
        cfg.org_data_path,
        subjects=cfg.split["val_org_subjects"] if subjects is None else subjects,
        objects=cfg.split["val_org_objects"] if objects is None else objects,
        data_mode=mode,
        dataset="org",
    )


def to_builtin(log):
    return {k: float(v) for k, v in sorted(log.items())}


def checkpoints_part(config_path, out):
    experiments = read_experiments()
    within = make_cfg("within_subject", config_path, "all_samples")
    every = within.split["train_org_subjects"], within.split["train_org_objects"]
    all_samples = torch.utils.data.ConcatDataset([org_dataset(within, m, *every) for m in ("train", "val")])
    loader = torch.utils.data.DataLoader(all_samples, batch_size=64, shuffle=False, num_workers=0)

    paths, probs, metrics = None, {}, {}
    for name, (split, variant) in experiments.items():
        checkpoint = CODE.parents[1] / "checkpoints" / name / "epoch_0119.tar"
        if not checkpoint.exists():
            print(f"{name}: no checkpoint, skipped")
            continue
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        network = VARIANTS[variant]()
        network.load_state_dict(state["model_state_dict"])
        network.eval()

        batch_paths, batch_probs = [], []
        with torch.no_grad():
            for batch in loader:
                inputs = network.get_inputs(batch, DEVICE)
                batch_probs.append(torch.sigmoid(network(inputs)["obj_logit"]).squeeze(1).numpy())
                batch_paths += [Path(p).relative_to(within.org_data_path).as_posix() for p in batch["path"]]
        assert paths is None or paths == batch_paths
        paths, probs[name] = batch_paths, np.concatenate(batch_probs)

        # the same steps as eval_ckpt.py, on this experiment's own split
        cfg = make_cfg(split, config_path, f"eval_{name}", str(checkpoint))
        val = org_dataset(cfg, "val")
        if len(val) == 0:
            metrics[name] = None
            print(f"{name}: no local val samples, metrics skipped")
            continue
        val_loader = torch.utils.data.DataLoader(val, batch_size=64, shuffle=False, num_workers=0)
        log, _ = evaluate(network, val_loader, DEVICE, cfg.loss_weights)
        log["epoch"] = state["epoch"]
        metrics[name] = to_builtin(log)
        print(f"{name}: {len(val)} val samples, accuracy {metrics[name]['VAL_Accuracy']:.4f}")

    order = np.argsort(paths)
    np.savez(
        out / "checkpoint_probs.npz",
        path=np.array(paths)[order],
        **{name: p[order] for name, p in probs.items()},
    )
    (out / "checkpoint_metrics.json").write_text(json.dumps(metrics, indent=2))


class SyntheticDataset(torch.utils.data.Dataset):
    """Samples that carry their own logit, so evaluate() scores known inputs."""

    def __init__(self, n, seed, objects):
        rng = np.random.default_rng(seed)
        objects = sorted(objects)
        n_trials = n // 6 + 1
        trial_targets = rng.choice(objects, n_trials)
        self.trial = rng.integers(0, n_trials, n)
        self.trial_id = np.array([f"s{t % 19 + 1}/{trial_targets[t]}_{t}" for t in self.trial])
        is_target = rng.random(n) < 1 / 6
        self.object = np.where(is_target, trial_targets[self.trial], rng.choice(objects, n))
        self.label = (rng.random(n) < 0.5).astype(np.int64)
        # logits that lean towards the label, with every confidence bin populated
        self.logit = (rng.normal(0, 2, n) + 1.5 * (2 * self.label - 1)).astype(np.float32)

    def __len__(self):
        return len(self.label)

    def __getitem__(self, i):
        return {
            "path": f"synthetic/{i}",
            "object": str(self.object[i]),
            "trial_id": str(self.trial_id[i]),
            "label": self.label[i],
            "logit": self.logit[i],
        }


class LogitModel(torch.nn.Module):
    """Stands in for InferenceNet: returns the logit stored in the batch."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((4,), 0.5))  # gives the L2 term something to sum

    def get_inputs(self, batch, device):
        return {"logit": batch["logit"].to(device)}

    def forward(self, inputs):
        return {"obj_logit": inputs["logit"].unsqueeze(1)}


def synthetic_part(config_path, out):
    cfg = make_cfg("within_subject", config_path, "synthetic_eval")
    objects = cfg.split["train_org_objects"]
    results, arrays = {}, {}
    for n, seed in ((1003, 0), (64, 1)):
        data = SyntheticDataset(n, seed, objects)
        loader = torch.utils.data.DataLoader(data, batch_size=64, shuffle=False, num_workers=0)
        log, _ = evaluate(LogitModel(), loader, DEVICE, cfg.loss_weights)
        log["epoch"] = 0
        key = f"n{n}_seed{seed}"
        results[key] = to_builtin(log)
        arrays.update({f"{key}_{f}": getattr(data, f) for f in ("logit", "label", "object", "trial_id")})
        print(f"synthetic {key}: accuracy {results[key]['VAL_Accuracy']:.4f}, auc {results[key]['VAL_AUC-ROC']:.4f}")
    np.savez(out / "synthetic_inputs.npz", **arrays)
    (out / "synthetic_metrics.json").write_text(json.dumps(results, indent=2))


def tensor_hash(obj):
    """sha256 over every tensor in a (nested) checkpoint dict, in key order."""
    h = hashlib.sha256()

    def walk(x, key=""):
        if isinstance(x, torch.Tensor):
            h.update(key.encode())
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                walk(x[k], f"{key}/{k}")
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, f"{key}/{i}")
        elif isinstance(x, (int, float, bool, str)) or x is None:
            h.update(f"{key}={x!r}".encode())

    walk(obj)
    return h.hexdigest()


def training_part(config_path, out):
    results = {}
    for variant, net_cls in VARIANTS.items():
        cfg = make_cfg("within_subject", config_path, f"train_{variant}")
        every = cfg.split["train_org_subjects"], cfg.split["train_org_objects"]
        train = torch.utils.data.Subset(org_dataset(cfg, "train", *every), range(96))
        val = torch.utils.data.Subset(org_dataset(cfg, "val", *every), range(40))

        torch.manual_seed(0)
        network = net_cls()
        train_loader = torch.utils.data.DataLoader(train, batch_size=32, shuffle=False, num_workers=0)
        val_loader = torch.utils.data.DataLoader(val, batch_size=32, shuffle=False, num_workers=0)
        trainer = Trainer(network, DEVICE, train_loader, val_loader, cfg)

        steps, evals = [], []
        train_step, validate = trainer.train_step, trainer.validate
        trainer.train_step = lambda batch, epoch: steps.append(train_step(batch, epoch)) or steps[-1]
        trainer.validate = lambda epoch: evals.append(validate(epoch)) or evals[-1]
        trainer.train_model(2)

        checkpoints = {}
        for epoch in range(2):
            # weights_only=True: a checkpoint holds only tensors and plain python values
            state = torch.load(
                cfg.checkpoints_folder / f"epoch_{epoch:04d}.tar",
                map_location="cpu",
                weights_only=True,
            )
            checkpoints[epoch] = {k: tensor_hash(state[k]) for k in ("model_state_dict", "optimizer_state_dict")}
            checkpoints[epoch]["scheduler_state_dict"] = tensor_hash(state["scheduler_state_dict"])
        results[variant] = {
            "steps": [{k: float(v) for k, v in s.items()} for s in steps],
            "val": [to_builtin(log) for log, _ in evals],
            "checkpoints": checkpoints,
        }
        print(f"train {variant}: {len(steps)} steps, last loss {steps[-1]['total']:.6f}")
    (out / "training.json").write_text(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--config", type=Path, default=CODE / "configs/config.toml")
    parser.add_argument("--data-path", type=Path, help="Optional override for paths.ORG_DATA_PATH")
    parser.add_argument("-o", "--out", type=Path, default=CODE / "tests/baseline")
    args = parser.parse_args()

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)

    # same data paths as the given config (unless --data-path is set), but experiment folders go to a temp dir
    exp_root = tempfile.mkdtemp(prefix="baseline_")
    try:
        config = tomlkit.parse(args.config.read_text())
        config["paths"]["EXP_ROOT"] = exp_root
        if args.data_path is not None:
            config["paths"]["ORG_DATA_PATH"] = str(args.data_path)
        tmp_config = Path(exp_root) / "config.toml"
        tmp_config.write_text(tomlkit.dumps(config))

        checkpoints_part(tmp_config, args.out)
        synthetic_part(tmp_config, args.out)
        training_part(tmp_config, args.out)
    finally:
        logging.shutdown()  # releases the log file init_experiment opened, so Windows can delete it
        shutil.rmtree(exp_root, ignore_errors=True)

    meta = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "platform": platform.platform(),
        "data": str(args.data_path or tomlkit.parse(args.config.read_text())["paths"]["ORG_DATA_PATH"]),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
