#!/bin/bash
# score base model, train, score the trained weights. batch 2 x accum 2 fits a 15 GB GPU
set -eo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/.."
DATA_ROOT=${DATA_ROOT:-data}
GT=${GT:-ground_truth/v3}
RUN=${RUN:-run}
PASSES=${PASSES:-1}
B=${EVAL_BATCH:-6}
mkdir -p results/base_${RUN} results/$RUN runs/$RUN
if [ ! -f results/base_${RUN}/metrics_v2.json ]; then
  python scripts/02_evaluate.py --data_root "$DATA_ROOT" --gt_dir $GT --splits test_unseen --out results/base_${RUN} --batch $B 2>&1 | tee results/base_${RUN}_log.txt
fi
if [ ! -f runs/$RUN/adapter/progress.json ]; then
  python scripts/03_finetune.py --data_root "$DATA_ROOT" --gt_dir $GT --out_dir runs/$RUN --epochs $PASSES --batch 2 --accum 2 2>&1 | tee results/${RUN}_train_console.txt
fi
python scripts/02_evaluate.py --data_root "$DATA_ROOT" --gt_dir $GT --splits test_unseen --out results/$RUN --adapter runs/$RUN/adapter --batch $B 2>&1 | tee results/${RUN}_log.txt
python scripts/06_review_page.py --data_root "$DATA_ROOT" --gt_dir $GT --results results/$RUN --out results/$RUN/review_robot_view.html
echo RUN_ALL_END
