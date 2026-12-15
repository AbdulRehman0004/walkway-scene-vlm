#!/bin/bash
# One full run. Stops at the first step that fails.
#   1. base model scored on the unseen-scene test set
#   2. LoRA training (PASSES=1 by default; a second pass was tried and did not help)
#   3. fine-tuned weights scored, review page built
# Batch 2 with --accum 2 trains like batch 4 and fits a 15 GB GPU. Nothing else may hold GPU memory.
set -eo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/.."
DATA_ROOT=${DATA_ROOT:-/content/ped/data}
GT=${GT:-ground_truth/v3}
RUN=${RUN:-run}
PASSES=${PASSES:-1}
B=${EVAL_BATCH:-6}
mkdir -p results/v3_baseline results/$RUN runs/$RUN
if [ ! -f results/v3_baseline/metrics_v2.json ]; then
  python scripts/02_evaluate.py --data_root "$DATA_ROOT" --gt_dir $GT --splits test_unseen --out results/v3_baseline --batch $B 2>&1 | tee results/v3_baseline_log.txt
fi
if [ ! -f runs/$RUN/adapter/progress.json ]; then
  python scripts/03_finetune.py --data_root "$DATA_ROOT" --gt_dir $GT --out_dir runs/$RUN --epochs $PASSES --batch 2 --accum 2 2>&1 | tee results/${RUN}_train_console.txt
fi
python scripts/02_evaluate.py --data_root "$DATA_ROOT" --gt_dir $GT --splits test_unseen --out results/$RUN --adapter runs/$RUN/adapter --batch $B 2>&1 | tee results/${RUN}_log.txt
python scripts/06_review_page.py --data_root "$DATA_ROOT" --gt_dir $GT --results results/$RUN --out results/$RUN/review_robot_view.html
echo RUN_ALL_END
