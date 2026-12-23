# Point & Grasp — Code

See the top-level [README.md](../README.md) for the full setup, preprocessing, training, evaluation, and expected results guide.

## Quick Reference (run from `code/`)

```bash
# 1. Preprocess raw ORG_dataset
python preprocess_data.py <data_root>

# 2. Train (dual | single; within_subject | cross_subject | cross_object)
python train.py --split within_subject --variant dual -ep dual_within

# 3. Evaluate a checkpoint
python eval_ckpt.py ../../checkpoints/0026_dual_branch_within_subject/epoch_0119.tar \
    --split within_subject --variant dual -o ../my_results/dual_within.json

# 4. Regression check against tests/baseline
python tests/make_baseline.py -c configs/config.toml -o /tmp/baseline_check
python tests/compare_baseline.py tests/baseline /tmp/baseline_check
```
