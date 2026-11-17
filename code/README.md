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

The datasets are read into memory once, so `-w` (DataLoader workers) defaults to 0;
an epoch of the Unity data takes about 2 s on a GPU.

## Reproducing the paper's numbers

The provided checkpoints were trained on Unity data in a form no handed-over script
produces: the hand in the object's frame and every positive three times. Both were read
off the checkpoints. `build_paper_dataset.py` in grasp_unity/model makes that data from
`preprocess_all_dataset.py`'s output, and `configs/hands_local_paper.toml` points at it.

```bash
python train.py scenarios/g_grab_unity_server_0601.toml -b 64 -ep paper_dual -c configs/hands_local_paper.toml --variant dual -nowb
python eval_ckpt.py scenarios/g_grab_unity_server_0601.toml experiments/paper_dual/checkpoints/epoch_0119.tar \
    --variant dual -c configs/hands_local_paper.toml -o experiments/paper_dual/eval_epoch_0119.json
```

Within-subject, epoch 119, val 2861 samples:

| | accuracy | precision | recall | ECE |
|---|---|---|---|---|
| paper, dual | 0.816 | 0.821 | 0.807 | 0.085 |
| provided checkpoint, dual | 0.816 | 0.821 | 0.813 | 0.082 |
| retrained, dual (mean of 3) | 0.817 | 0.815 | 0.824 | 0.080 |
| paper, single | 0.813 | 0.791 | 0.837 | 0.070 |
| provided checkpoint, single | 0.805 | 0.793 | 0.832 | 0.073 |
| retrained, single (mean of 3) | 0.805 | 0.785 | 0.846 | 0.078 |

`configs/hands_local_full.toml` (all six pairs per capture, as preprocessed) and
`configs/hands_local_aug.toml` (positives tripled by rotation, `augment_positives.py`)
train on other forms of the same data; their numbers are not comparable to the paper's.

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

- Weight decay and the `regular` loss term both penalise the weights.
