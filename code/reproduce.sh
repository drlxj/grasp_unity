#!/bin/bash
# Reproduce the 0026 within-subject / cross-subject / cross-object results.
#
#   bash reproduce.sh eval            # evaluate the provided epoch_0119 checkpoints (minutes)
#   bash reproduce.sh train           # retrain all 8 models from scratch (120 epochs each)
#   bash reproduce.sh eval 0026_dual_branch_cross_object   # only one experiment
#
# Run from the code/ directory. Set CUDA_VISIBLE_DEVICES yourself if needed.
set -e
MODE=${1:-eval}
ONLY=$2
CKPT_ROOT=../checkpoints
OUT_ROOT=../my_results

# name | scenario | project config | model variant
EXPERIMENTS="
0026_single_branch_within_subject|scenarios/g_grab_unity_server_0601.toml|configs/hands.toml|single
0026_dual_branch_within_subject|scenarios/g_grab_unity_server_0601.toml|configs/hands.toml|dual
0026_single_branch_cross_subject|scenarios/g_grab_cross_subject_0601.toml|configs/hands.toml|single
0026_dual_branch_cross_subject|scenarios/g_grab_cross_subject_0601.toml|configs/hands.toml|dual
0026_single_branch_cross_object|scenarios/g_grab_cross_object_0601.toml|configs/hands.toml|single
0026_dual_branch_cross_object|scenarios/g_grab_cross_object_0601.toml|configs/hands.toml|dual
0026_grab_within_subject|scenarios/g_grab_within_subject_0601_eval_on_ours.toml|configs/hands_grab.toml|dual
0026_grab_within_subject_test_grab|scenarios/g_grab_within_subject_0601.toml|configs/hands_grab.toml|dual
"

for line in $EXPERIMENTS; do
  IFS="|" read -r NAME SCENARIO CONFIG VARIANT <<< "$line"
  if [ -n "$ONLY" ] && [ "$ONLY" != "$NAME" ]; then continue; fi
  echo "===== $NAME ($MODE, $VARIANT)"
  if [ "$MODE" = "eval" ]; then
    python eval_ckpt.py "$SCENARIO" "$CKPT_ROOT/$NAME/epoch_0119.tar" --variant "$VARIANT" \
      -c "$CONFIG" -b 64 -o "$OUT_ROOT/$NAME.json"
  elif [ "$MODE" = "train" ]; then
    # add -nowb if you do not want to log to wandb
    python train.py "$SCENARIO" -b 64 -ep "$NAME" -c "$CONFIG" --variant "$VARIANT"
  else
    echo "unknown mode $MODE (use eval or train)"; exit 1
  fi
done
