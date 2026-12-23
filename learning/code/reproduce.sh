#!/bin/bash
# Reproduce the 0026 within-subject / cross-subject / cross-object results.
#
#   bash reproduce.sh eval            # evaluate every epoch_0119 checkpoint found in checkpoints/ (minutes)
#   bash reproduce.sh train           # retrain all 8 models from scratch (120 epochs each)
#   bash reproduce.sh eval 0026_dual_branch_cross_object   # only one experiment
#
# Run from the code/ directory. Set CUDA_VISIBLE_DEVICES yourself if needed.
set -e
MODE=${1:-eval}
ONLY=$2
CKPT_ROOT=../../checkpoints
OUT_ROOT=../my_results
CONFIG=configs/config.toml

# name | split | model variant
EXPERIMENTS="
0026_single_branch_within_subject|within_subject|single
0026_dual_branch_within_subject|within_subject|dual
0026_single_branch_cross_subject|cross_subject|single
0026_dual_branch_cross_subject|cross_subject|dual
0026_single_branch_cross_object|cross_object|single
0026_dual_branch_cross_object|cross_object|dual
0026_grab_within_subject|grab_to_org|dual
0026_grab_within_subject_test_grab|grab_within_subject|dual
"

for line in $EXPERIMENTS; do
  IFS="|" read -r NAME SPLIT VARIANT <<< "$line"
  if [ -n "$ONLY" ] && [ "$ONLY" != "$NAME" ]; then continue; fi
  echo "===== $NAME ($MODE, $SPLIT, $VARIANT)"
  if [ "$MODE" = "eval" ]; then
    if [ ! -f "$CKPT_ROOT/$NAME/epoch_0119.tar" ]; then echo "skipped: no $CKPT_ROOT/$NAME/epoch_0119.tar"; continue; fi
    python eval_ckpt.py "$CKPT_ROOT/$NAME/epoch_0119.tar" --split "$SPLIT" --variant "$VARIANT" \
      -c "$CONFIG" -o "$OUT_ROOT/$NAME.json"
  elif [ "$MODE" = "train" ]; then
    # add -nowb if you do not want to log to wandb
    python train.py --split "$SPLIT" --variant "$VARIANT" -c "$CONFIG" -ep "$NAME"
  else
    echo "unknown mode $MODE (use eval or train)"; exit 1
  fi
done
