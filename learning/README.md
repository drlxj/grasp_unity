# Point & Grasp: Gesture-Object Likelihood Model

Given a 3D hand pose (21 joints relative to the wrist, 63-D) and a candidate object's Basis Point Set representation (4096-D, subsampled to 1024-D), this model predicts the likelihood that the hand gesture is compatible with grasping that object. It supports both a **dual-branch** architecture (separate hand/object MLPs with a fusion head) and a **single-branch** baseline across within-subject, cross-subject, and cross-object evaluation protocols.

> **Paper**: *Point & Grasp* (link / BibTeX TBD). The codebase builds upon the classifier design from *Object Pop-up* (Petrov et al., CVPR 2023; see `code/LICENSE`).

---

## 1. Environment Setup

Create and activate the conda environment from `code/environment.yml`:

```bash
conda env create -f code/environment.yml
conda activate grasp-classifier
```

*(For GPU training with a specific CUDA version, install the matching PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/) after creating the environment.)*

---

## 2. Dataset Download

1. Download **ORG_dataset** from: **[Download Link TBD]** *(or run the download command TBD)*.
2. Extract it so that raw captures follow this layout:

```text
<data_root>/
└── ORG_dataset/
    ├── s1/
    │   ├── alarmclock/
    │   │   └── .../all_trials.json
    │   └── ...
    ├── s2/
    └── ... (s1–s15, s17–s20)
```

> **Optional (GRAB baseline)**: To run the `grab_within_subject` or `grab_to_org` splits, register at [grab.is.tue.mpg.de](https://grab.is.tue.mpg.de) to obtain GRAB-derived data and set `GRAB_PATH` in `code/configs/config.toml`.

---

## 3. Data Preprocessing

From `code/`, run the single preprocessing pipeline on the `<data_root>` containing `ORG_dataset/`:

```bash
cd code
python preprocess_data.py <data_root>
```

This converts all 6 hand-object pairs per trial into object-frame `.npz` files with 3× hard-linked positive samples, writing the preprocessed dataset to `<data_root>/preprocessed_dataset/` (override with `--out <path>` if needed).

Then point `ORG_DATA_PATH` in `code/configs/config.toml` to that **preprocessed** folder (used by `train.py` and `eval_ckpt.py`):

```toml
[paths]
EXP_ROOT = "./experiments"
ORG_DATA_PATH = "/path/to/<data_root>/preprocessed_dataset"
GRAB_PATH = ""  # optional, only needed for GRAB baseline splits
```

---

## 4. Training & Evaluation

All commands below are run from the `code/` directory.

### Train a model

Training logs loss, metrics, and calibration plots to Weights & Biases by default (run `wandb login` once beforehand; configure `[wandb]` in `configs/config.toml`, or pass `-nowb` to disable W&B):

```bash
# Dual-branch model on the within-subject split (default: 120 epochs)
python train.py --split within_subject --variant dual -ep dual_within

# Switch split (within_subject | cross_subject | cross_object | grab_within_subject | grab_to_org)
# or architecture (dual | single)
python train.py --split cross_subject --variant single -ep single_cross_subj
```

### Evaluate a single checkpoint

```bash
python eval_ckpt.py ../../checkpoints/0026_dual_branch_within_subject/epoch_0119.tar \
    --split within_subject --variant dual \
    -o ../my_results/dual_within.json
```

Evaluation prints Accuracy, Precision, Recall, F1, ECE, AUC-ROC, and Trial Top-1/Top-3 accuracy, writes all metrics to the JSON file, and saves `ece_histogram.png`, `threshold_plot.png`, and `per_object_metrics.png` under `code/experiments/`.

### Reproduce all experiments

```bash
bash reproduce.sh eval                                  # evaluate all provided epoch_0119 checkpoints
bash reproduce.sh eval 0026_dual_branch_cross_subject   # evaluate one experiment
bash reproduce.sh train                                 # retrain all models from scratch (120 epochs)
```

---

## 5. Expected Results

Validation-split metrics at epoch 119 for the provided checkpoints (`checkpoints/<experiment>/epoch_0119.tar` at the repository root):

| Experiment | Split | Variant | Accuracy | Precision | Recall | F1-Score | AUC-ROC | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0026_dual_branch_within_subject` | `within_subject` | dual | 0.8158 | 0.8207 | 0.8133 | 0.8170 | 0.9000 | 0.0820 |
| `0026_single_branch_within_subject` | `within_subject` | single | 0.8053 | 0.7930 | 0.8320 | 0.8120 | 0.8843 | 0.0729 |
| `0026_dual_branch_cross_subject` | `cross_subject` | dual | 0.8236 | 0.7735 | 0.8492 | 0.8096 | 0.9020 | 0.0909 |
| `0026_single_branch_cross_subject` | `cross_subject` | single | 0.8154 | 0.7644 | 0.8413 | 0.8010 | 0.8959 | 0.0773 |
| `0026_dual_branch_cross_object` | `cross_object` | dual | 0.5737 | 0.6000 | 0.3840 | 0.4683 | 0.6101 | 0.2908 |
| `0026_single_branch_cross_object` | `cross_object` | single | 0.5267 | 0.5286 | 0.2960 | 0.3795 | 0.5950 | 0.3377 |
| `0026_grab_within_subject` | `grab_to_org` | dual | 0.4946 | 0.5000 | 0.0021 | 0.0041 | 0.4547 | 0.5038 |
| `0026_grab_within_subject_test_grab` | `grab_within_subject` | dual | 0.8525 | 0.9294 | 0.7628 | — | — | 0.1221 |

*(Retraining from scratch will vary slightly due to random initialization, data shuffling, and dropout.)*

---

## 6. Project Structure

```text
code/
├── configs/config.toml            # paths, W&B settings, hyperparameters, and all splits
├── preprocess_data.py             # CLI entry point: ORG_dataset -> preprocessed .npz
├── train.py                       # training entry point (--split, --variant, -ep)
├── eval_ckpt.py                   # single-checkpoint evaluation + calibration plots
├── reproduce.sh                   # batch eval / train over all experiments
├── assets/unity_objects.npz       # object point clouds and BPS basis for preprocessing
├── point_and_grasp/
│   ├── core/                      # config.py, losses.py, trainer.py, evaluation.py, metrics.py, plots.py
│   ├── data/                      # dataset.py (ORG & GRAB loader), preprocess.py
│   └── models/                    # dual_branch.py, single_branch.py
└── tests/                         # regression baseline scripts (make_baseline.py, compare_baseline.py)
```
