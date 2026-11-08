"""Record what the original code outputs, before any cleanup.

Run from code/:
    python tests/make_baseline.py -c configs/hands_local.toml -o tests/baseline

Everything runs on the CPU with a fixed seed, so two runs give identical files
(check with tests/compare_baseline.py). Three parts:

1. checkpoints: each checkpoint's probability for every sample of the local
   dataset, and the metrics eval_ckpt.py reports on its scenario's val split.
2. synthetic_eval: Trainer.eval_model on made-up probabilities and labels with
   both classes, since the local dataset has no negatives.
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

from popup.core.generator import Generator
from popup.core.trainer import Trainer
from popup.data.dataset import InferDataset
from popup.models import object_popup, object_popup_single_branch
from popup.utils.exp import init_experiment

DEVICE = torch.device("cpu")
VARIANTS = {"dual": object_popup.InferenceNet, "single": object_popup_single_branch.InferenceNet}
WITHIN_SCENARIO = CODE / "scenarios/g_grab_unity_server_0601.toml"


def read_experiments():
    """name -> (scenario, variant), taken from reproduce.sh so the two never disagree."""
    text = (CODE / "reproduce.sh").read_text()
    block = text.split('EXPERIMENTS="')[1].split('"')[0]
    experiments = {}
    for line in block.split():
        name, scenario, _, variant = line.split("|")
        experiments[name] = (CODE / scenario, variant)
    return experiments


def make_cfg(scenario, project_config, exp_name, checkpoint=None):
    # init_experiment splits resume_checkpoint at ":", which would break on "E:\...",
    # so it gets a placeholder and the real path is set afterwards
    args = argparse.Namespace(
        scenario=scenario, project_config=project_config, batch_size=64, workers=0, lr=None,
        no_wandb=True, experiment_prefix=None, resume_checkpoint="none", exp_name=exp_name,
    )
    cfg = init_experiment(args, train=False)
    cfg.checkpoint_path = checkpoint
    return cfg


def hog_dataset(cfg, mode, subjects=None, objects=None):
    return InferDataset(
        cfg, cfg.hog_path,
        subjects=cfg.split["val_hog_subjects"] if subjects is None else subjects,
        objects=cfg.split["val_hog_objects"] if objects is None else objects,
        actions=cfg.split["val_actions"], data_mode=mode, dataset="hog",
    )


def to_builtin(log):
    return {k: float(v) for k, v in sorted(log.items())}


def checkpoints_part(project_config, out):
    experiments = read_experiments()
    within = make_cfg(WITHIN_SCENARIO, project_config, "all_samples")
    every = within.split["train_hog_subjects"], within.split["train_hog_objects"]
    all_samples = torch.utils.data.ConcatDataset([hog_dataset(within, m, *every) for m in ("train", "val")])
    loader = torch.utils.data.DataLoader(all_samples, batch_size=64, shuffle=False, num_workers=0)

    paths, probs, metrics = None, {}, {}
    for name, (scenario, variant) in experiments.items():
        checkpoint = CODE.parent / "checkpoints" / name / "epoch_0119.tar"
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        network = VARIANTS[variant](**within.model_params)
        network.load_state_dict(state["model_state_dict"])
        network.eval()

        batch_paths, batch_probs = [], []
        with torch.no_grad():
            for batch in loader:
                inputs = network.get_inputs(batch, DEVICE)
                batch_probs.append(torch.sigmoid(network(inputs)["obj_logit"]).squeeze(1).numpy())
                batch_paths += [Path(p).relative_to(within.hog_path).as_posix() for p in batch["path"]]
        assert paths is None or paths == batch_paths
        paths, probs[name] = batch_paths, np.concatenate(batch_probs)

        # the same steps as eval_ckpt.py, on this experiment's own split
        cfg = make_cfg(scenario, project_config, f"eval_{name}", str(checkpoint))
        val = hog_dataset(cfg, "val")
        if len(val) == 0:
            metrics[name] = None
            print(f"{name}: no local val samples, metrics skipped")
            continue
        val_loader = torch.utils.data.DataLoader(val, batch_size=64, shuffle=False, num_workers=0)
        trainer = Trainer(network, DEVICE, val_loader, val_loader, cfg, generator=Generator(DEVICE, cfg))
        log, _ = trainer.eval_model(state["epoch"], n_counter=1, has_figure=True)
        metrics[name] = to_builtin(log)
        print(f"{name}: {len(val)} val samples, accuracy {metrics[name]['VAL_Accuracy']:.4f}")

    order = np.argsort(paths)
    np.savez(out / "checkpoint_probs.npz", path=np.array(paths)[order],
             **{name: p[order] for name, p in probs.items()})
    (out / "checkpoint_metrics.json").write_text(json.dumps(metrics, indent=2))


class SyntheticDataset(torch.utils.data.Dataset):
    """Samples that carry their own logit, so eval_model's metrics get known inputs."""

    def __init__(self, n, seed):
        rng = np.random.default_rng(seed)
        objects = sorted(read_objects())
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
            "path": f"synthetic/{i}", "object": str(self.object[i]), "trial_id": str(self.trial_id[i]),
            "label": self.label[i], "logit": self.logit[i],
            "sbj_joint_pos": np.zeros((21, 3), np.float32), "obj_translation": np.zeros(3, np.float32),
        }


class LogitModel(torch.nn.Module):
    """Stands in for InferenceNet: returns the logit stored in the batch."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((4,), 0.5))  # gives the L2 term something to sum

    def get_inputs(self, batch, device, n_counter=1):
        return {"logit": batch["logit"].to(device)}

    def forward(self, inputs, **kwargs):
        return {"obj_logit": inputs["logit"].unsqueeze(1), "obj_translation": None}


def read_objects():
    return tomlkit.parse(WITHIN_SCENARIO.read_text())["split"]["train_hog_objects"]


def synthetic_part(project_config, out):
    cfg = make_cfg(WITHIN_SCENARIO, project_config, "synthetic_eval")
    results, arrays = {}, {}
    for n, seed in ((1003, 0), (64, 1)):
        data = SyntheticDataset(n, seed)
        loader = torch.utils.data.DataLoader(data, batch_size=64, shuffle=False, num_workers=0)
        trainer = Trainer(LogitModel(), DEVICE, loader, loader, cfg, generator=Generator(DEVICE, cfg))
        log, _ = trainer.eval_model(0, n_counter=1, has_figure=True)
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


def training_part(project_config, out):
    results = {}
    for variant, net_cls in VARIANTS.items():
        cfg = make_cfg(WITHIN_SCENARIO, project_config, f"train_{variant}")
        every = cfg.split["train_hog_subjects"], cfg.split["train_hog_objects"]
        train = torch.utils.data.Subset(hog_dataset(cfg, "train", *every), range(96))
        val = torch.utils.data.Subset(hog_dataset(cfg, "val", *every), range(40))

        torch.manual_seed(0)
        network = net_cls(**cfg.model_params)
        train_loader = torch.utils.data.DataLoader(train, batch_size=32, shuffle=False, num_workers=0)
        val_loader = torch.utils.data.DataLoader(val, batch_size=32, shuffle=False, num_workers=0)
        trainer = Trainer(network, DEVICE, train_loader, val_loader, cfg, generator=Generator(DEVICE, cfg))

        steps, evals = [], []
        train_step, eval_model = trainer.train_step, trainer.eval_model
        trainer.train_step = lambda batch, epoch: steps.append(train_step(batch, epoch)) or steps[-1]
        trainer.eval_model = lambda *a, **k: evals.append(eval_model(*a, **k)) or evals[-1]
        trainer.train_model(2)

        checkpoints = {}
        for epoch in range(2):
            # the optimizer state keeps the learning rate as a tomlkit object, so weights_only=True refuses it
            state = torch.load(cfg.checkpoints_folder / f"epoch_{epoch:04d}.tar", map_location="cpu",
                               weights_only=False)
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
    parser.add_argument("-c", "--project-config", type=Path, default=CODE / "configs/hands_local.toml")
    parser.add_argument("-o", "--out", type=Path, default=CODE / "tests/baseline")
    args = parser.parse_args()

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)

    # same data paths as the given config, but experiment folders go to a temporary directory
    exp_root = tempfile.mkdtemp(prefix="baseline_")
    try:
        config = tomlkit.parse(args.project_config.read_text())
        config["EXP_ROOT"] = exp_root
        project_config = Path(exp_root) / "project_config.toml"
        project_config.write_text(tomlkit.dumps(config))

        checkpoints_part(project_config, args.out)
        synthetic_part(project_config, args.out)
        training_part(project_config, args.out)
    finally:
        logging.shutdown()  # releases the log file init_experiment opened, so Windows can delete it
        shutil.rmtree(exp_root, ignore_errors=True)

    meta = {
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "sklearn": sklearn.__version__, "platform": platform.platform(),
        "data": str(tomlkit.parse(args.project_config.read_text())["HOG_PATH"]),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
