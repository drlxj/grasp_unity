# Point & Grasp: Gesture-Object Likelihood Model

Given a 3D hand pose (21 joints relative to the wrist, 63-D) and a candidate object's Basis Point Set representation (4096-D, subsampled to 1024-D), this model predicts the likelihood that the hand gesture is compatible with grasping that object. It supports both a **dual-branch** architecture (separate hand/object MLPs with a fusion head) and a **single-branch** baseline across within-subject, cross-subject, and cross-object evaluation protocols.

> **Paper**: *Point & Grasp* (link / BibTeX TBD). The codebase builds upon the classifier design from *Object Pop-up* (Petrov et al., CVPR 2023; see `code/LICENSE`).

---

## 1. Set up

```bash
git clone https://github.com/drlxj/grasp_unity.git D:/grasp_unity   # or any other short path
cd D:/grasp_unity
conda env create -f environment.yml
conda activate point-and-grasp
```

On Windows this installs the CPU build of PyTorch. For training on a GPU, see the comments in
[environment.yml](../environment.yml).

---

## 2. Download the dataset

1. Download **ORG_dataset**: **[link TBD]**
2. Extract it into `dataset/` at the root of the repository:

```text
dataset/
└── ORG_dataset/
    ├── s1/
    │   ├── alarmclock/
    │   │   └── .../all_trials.json
    │   └── ...
    ├── s2/
    └── ... (s1–s15, s17–s20)
```

> **Optional (GRAB baseline)**: the `grab_within_subject` and `grab_to_org` splits also need data derived from GRAB. Register at [grab.is.tue.mpg.de](https://grab.is.tue.mpg.de) and set `GRAB_PATH` in `code/configs/config.toml`.

---

## 3. Preprocess

```bash
cd learning/code
python preprocess_data.py
```

This writes `dataset/preprocessed_dataset_paper/`, which training and evaluation read by default. All 6 hand-object pairs of a trial become `.npz` files in the object's frame, and every positive sample is stored 3 times (as hard links).

**Dataset in another place?** Run `python preprocess_data.py <folder containing ORG_dataset>`, then set `ORG_DATA_PATH` in `configs/config.toml` to the output folder.

**Your own recordings** from the Unity scene `DataCollection`:

```bash
python preprocess_data.py --raw ../../collected_data --out ../../dataset/preprocessed_collected_data
```

Then set `ORG_DATA_PATH` to `"../../dataset/preprocessed_collected_data"`, and list your subject numbers in the split you use in `configs/config.toml`.

---

## 4. Train and evaluate

Run all commands below from `learning/code/`.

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

Evaluation prints Accuracy, Precision, Recall, F1, ECE, AUC-ROC, and Trial Top-1/Top-3 accuracy, writes all metrics to the JSON file, and saves `ece_histogram.png`, `threshold_plot.png`, and `per_object_metrics.png` under `learning/code/experiments/`.

### Reproduce all experiments

```bash
bash reproduce.sh eval                                  # evaluate every checkpoint in checkpoints/
bash reproduce.sh eval 0026_dual_branch_within_subject  # evaluate one experiment
bash reproduce.sh train                                 # retrain all models from scratch (120 epochs)
```

The repository includes one checkpoint, `0026_dual_branch_within_subject`, the one the Unity backend uses. `eval` skips the experiments whose checkpoint is missing. *(Download for the other seven: TBD.)* On Windows, run the script in Git Bash.

---

## 5. Expected results

Validation-split metrics at epoch 119. The logs of the original runs are in [reference_results/](reference_results/).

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

## 6. Code structure

```text
learning/code/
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

`tests/` checks that a code change leaves the numbers unchanged: `make_baseline.py` records them and `compare_baseline.py` compares two recordings. The recording in `tests/baseline/` was made with an older version of the preprocessed dataset, so record your own before you change the code:

```bash
python tests/make_baseline.py -o ../my_results/baseline_before
# ... change the code ...
python tests/make_baseline.py -o ../my_results/baseline_after
python tests/compare_baseline.py ../my_results/baseline_before ../my_results/baseline_after
```
