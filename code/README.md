# Grasp-compatibility classifier: code

Given a hand pose and an object, the model predicts whether the hand can grasp
that object: one logit, trained against `oor_label` with binary cross-entropy.

- hand: 21 joints relative to the wrist, 63 values
- object: its BPS feature (4096 values, every 4th used, so 1024)

The code started from [Object pop-up](https://virtualhumans.mpi-inf.mpg.de/object_popup/)
(Petrov et al., CVPR 2023; see `LICENSE`). Only the training and evaluation of this
classifier are left.

## What is training, what is evaluation

```
train.py                  training entry point: trains, and validates after every epoch
eval_ckpt.py              evaluation entry point: one checkpoint on a scenario's val split
reproduce.sh              runs both over the 8 provided experiments
popup/
  data/dataset.py         reads the preprocessed .npz files, splits sessions 80/20     (both)
  models/object_popup.py  dual-branch model: hand MLP + object MLP -> fusion MLP      (both)
  models/object_popup_single_branch.py   single-branch model: one MLP              (both)
  core/losses.py          BCE + weighted L2 on the weights                            (both)
  core/trainer.py         optimizer, scheduler, epoch loop, checkpoints              training
  core/evaluation.py      runs a model over a loader, computes every metric/figure   (both)
  core/metrics.py         accuracy/precision/recall/F1/AUC, ECE, per object, trial top-k
  core/plots.py           reliability diagram, threshold sweep, per-object bars
  utils/exp.py            builds the config from a project config and a scenario      (both)
scenarios/*.toml          what to train on: datasets, split, epochs, lr, loss weights
configs/*.toml            where things are: data folders, experiment folder, wandb account
tests/                    baseline of the outputs, to check a refactor changes no number
```

`Trainer.validate` and `eval_ckpt.py` both call `evaluation.evaluate`, so training and
evaluation report the same metrics.

## Run

From this folder:

```bash
# evaluate a checkpoint
python eval_ckpt.py scenarios/g_grab_unity_server_0601.toml ../checkpoints/0026_dual_branch_within_subject/epoch_0119.tar \
    --variant dual -c configs/hands.toml -o ../my_results/dual_within.json

# train from scratch into experiments/<name>; -nowb skips wandb
python train.py scenarios/g_grab_unity_server_0601.toml -ep <name> -c configs/hands.toml --variant dual -nowb
```

`-ep <name>` resumes `experiments/<name>` from its latest checkpoint when it exists,
`-ep <name>:<epoch>` from that epoch, and `-rc <path to .tar>` starts a new experiment from a checkpoint.
`configs/hands_local.toml` points at the local copy of the Unity data and
`scenarios/debug_local.toml` trains one epoch.

## Checking a refactor

```bash
python tests/make_baseline.py -c configs/hands_local.toml -o ../new_baseline
python tests/compare_baseline.py tests/baseline ../new_baseline    # prints "identical"
```

`make_baseline.py` records every checkpoint's predictions on the local data, the metrics on
made-up probabilities, and two epochs of training on the CPU. A change meant to keep the
numbers must leave the output identical; a change meant to alter them regenerates `tests/baseline`
in the same commit.

## Known issues, not fixed yet

- The validation loss applies the sigmoid twice (`KNOWN BUG` in `core/evaluation.py`).
  It only affects the logged `VAL_obj_logit` / `VAL_total`, not the metrics.
- Weight decay and the `regular` loss term both penalise the weights.
- Resuming from epoch N trains epoch N again.
- The positive/negative counts printed by `InferDataset` are counted before the object filter.
- The order of samples within a session depends on Python's string hashing (`set`), so it
  differs between processes; with shuffling on this does not matter for training.
