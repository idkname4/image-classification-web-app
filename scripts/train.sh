#!/usr/bin/env bash
set -euo pipefail

DATA_DIR=${1:-}
RAW_DIR=${2:-}
EPOCHS=${3:-5}
BATCH=${4:-32}
LR=${5:-1e-3}
WD=${6:-1e-4}
FREEZE=${7:-}

if [[ "$FREEZE" == "freeze" ]]; then
  FREEZE_FLAG=--freeze_backbone
else
  FREEZE_FLAG=
fi

if [[ -n "$RAW_DIR" ]]; then
  echo "Training from raw root '$RAW_DIR' (auto split val)..."
  python -m src.train --raw_dir "$RAW_DIR" --epochs "$EPOCHS" --batch_size "$BATCH" --lr "$LR" --weight_decay "$WD" $FREEZE_FLAG
else
  if [[ -z "$DATA_DIR" ]]; then DATA_DIR=data; fi
  echo "Training with data at '$DATA_DIR'..."
  python -m src.train --data_dir "$DATA_DIR" --epochs "$EPOCHS" --batch_size "$BATCH" --lr "$LR" --weight_decay "$WD" $FREEZE_FLAG
fi

