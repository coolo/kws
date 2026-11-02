#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

epochs="${1:-300}"
batch_size="${2:-128}"
patience="${EARLY_STOPPING_PATIENCE:-25}"

# Rescan the labeled training folders, train with the wide CRNN settings,
# convert the best validation checkpoint, then refresh scores/names in the
# training folders as the original script did. The *.new folders are validation
# only and are not renamed or used for gradient updates.
env2/bin/python train.py \
  --data_bad=../tf2/schlecht \
  --data_good=../tf2/gut \
  --rescan \
  --epochs "$epochs" \
  --patience "$patience" \
  --batch_size "$batch_size" \
  --learning_rate 0.0008

env2/bin/python convert_model.py \
  --weights saved.model.keras \
  --output model.tflite \
  --quantization dynamic \
  --skip-test \
  --batch-size 1

for class_dir in ../tf2/gut ../tf2/schlecht; do
  (
    cd "$class_dir"
    OMP_NUM_THREADS=1 "$ROOT_DIR/env2/bin/python" "$ROOT_DIR/label_wav.py" \
      --rename --move --model "$ROOT_DIR/model.tflite" '*.wav'
  )
done
