# Reproducing the 0026 split experiments (within-subject / cross-subject / cross-object)

This package contains the code, final checkpoints and reference metrics for the
grasp-compatibility classifier evaluated under three splits, with a single-branch
and a dual-branch model, plus a GRAB-trained baseline.

```
grab_inference_0026/
├── code/                  # training / evaluation code (snapshot of ~/popup/grab-inference, Dec 2025)
│   ├── eval_ckpt.py       # evaluate a checkpoint on the validation split (no training)
│   ├── reproduce.sh       # runs all 8 experiments (eval or train)
│   ├── train.py           # training script, --variant {dual,single}
│   ├── popup/models/object_popup.py                # dual-branch model
│   ├── popup/models/object_popup_single_branch.py  # single-branch model
│   ├── scenarios/         # split definitions (subjects / objects) + hyper-parameters
│   ├── configs/           # data / experiment paths, wandb account
│   ├── tests/             # baseline of the outputs, to check refactors
│   └── README.md          # which file does what
├── checkpoints/<experiment>/epoch_0119.tar     # final model (epoch 119 of 120)
└── reference_results/<experiment>/run-*/        # original wandb summary, config, console log
```

## Expected results (validation split, epoch 119)

| Experiment | Split | Model | Accuracy | Precision | Recall | ECE |
|---|---|---|---|---|---|---|
| `0026_single_branch_within_subject` | within-subject | single | 0.8060 | 0.7914 | 0.8368 | 0.0699 |
| `0026_dual_branch_within_subject` | within-subject | dual | 0.8134 | 0.8207 | 0.8071 | 0.0848 |
| `0026_single_branch_cross_subject` | cross-subject | single | 0.8114 | 0.7626 | 0.8346 | 0.0762 |
| `0026_dual_branch_cross_subject` | cross-subject | dual | 0.8219 | 0.7754 | 0.8425 | 0.0897 |
| `0026_single_branch_cross_object` | cross-object | single | 0.5293 | 0.5337 | 0.2960 | 0.3377 |
| `0026_dual_branch_cross_object` | cross-object | dual | 0.5658 | 0.5897 | 0.3680 | 0.2994 |
| `0026_grab_within_subject` | train GRAB → test ours | dual | 0.4946 | 0.5000 | 0.0021 | 0.5040 |
| `0026_grab_within_subject_test_grab` | train GRAB → test GRAB | dual | 0.8525 | 0.9294 | 0.7628 | 0.1221 |

`bash reproduce.sh eval` on these checkpoints gives exactly these numbers (verified on saimaa).
F1, AUC-ROC and trial top-1/top-3 are also written to the output json.

## Setup

1. Environment: `conda env create -f code/environment.yml`: the packages the code imports, pinned to the
   versions of the original runs on saimaa (`grab` env; full pip list in `reference_results/*/run-*/requirements.txt`).
2. Data. The project configs point to these folders on **saimaa** (readable there):

   | Config key | Path | Size | Used by |
   |---|---|---|---|
   | `HOG_PATH` (both configs) | `/work/luox4/object_popup_data/unity_data_collection/unity_data_collection_20250805_pos=neg` | 506 MB | all (our VR dataset) |
   | `GRAB_PATH` in `configs/hands.toml` | `/work/luox4/object_popup_data/preprocessed_grab/grab_hands` | 1.5 GB | single/dual runs (0 GRAB samples are actually used) |
   | `GRAB_PATH` in `configs/hands_grab.toml` | `/work/luox4/object_popup_data/preprocessed_grab/grab_hands_pos=neg` | 2.3 GB | GRAB baselines |

   On another machine, copy the data and edit `GRAB_PATH` / `HOG_PATH` in both files under `code/configs/`.
   GRAB is licensed: register at https://grab.is.tue.mpg.de before using GRAB-derived data.

## Run

All commands from `code/`:

```bash
cd code
export CUDA_VISIBLE_DEVICES=0

bash reproduce.sh eval                                   # all 8 checkpoints → ../my_results/<exp>.json
bash reproduce.sh eval 0026_dual_branch_cross_subject    # a single one
bash reproduce.sh train                                  # retrain everything (120 epochs each)
```

Experiment folders (logs, checkpoints, wandb) are created under `code/experiments/` (`EXP_ROOT` in the configs).
Training logs to wandb by default (`WANDB_PROJECT` / `WANDB_ENTITY` in the project configs);
add `-nowb` to the `train.py` line in `reproduce.sh` or change them to your own.

## Things to know

- **Single vs dual branch** is chosen with `--variant`. A checkpoint is loaded strictly, so a wrong variant fails immediately.
  - dual: hand MLP (63→256) + object MLP (1024 BPS→256) → fusion MLP → logit
  - single: one MLP on the concatenated 1087-d input (63 hand + 1024 object BPS)
- **Split definitions** are the `[split]` tables in the scenario files. The within-subject runs use
  `g_grab_unity_server_0601.toml`.
- **The two GRAB baselines** both train on GRAB with `configs/hands_grab.toml`. They differ only in the validation set:
  `0026_grab_within_subject` validates on our VR data (scenario `g_grab_within_subject_0601_eval_on_ours.toml`,
  reconstructed from the editor history at the time of that run); `..._test_grab` validates on GRAB.
  There are no GRAB baselines for cross-subject / cross-object yet.
- **Retraining will not give bit-identical numbers** (random init, augmentation, shuffling, cudnn). Expect small differences.
- **Use `eval_ckpt.py` for evaluation, not `train.py -ep <name>:119`.** Resuming now starts at the epoch after the
  checkpoint, so with 120 epochs this does nothing. The original code restarted at the checkpoint's own epoch,
  so it trained epoch 119 once more before validating. `0026_dual_branch_cross_object` was re-run that way;
  its checkpoint and the table above correspond to the last of its three wandb runs
  (`reference_results/0026_dual_branch_cross_object/run-20251204_133229-*`).
- Validation loads val-split data only; `val_*_subjects = []` for a dataset means it contributes 0 samples.
