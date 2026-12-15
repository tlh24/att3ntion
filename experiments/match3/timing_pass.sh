#!/usr/bin/bash
# Uncontended wall-clock for the in-house arms.
#
# The sweep runs 8 jobs per node, so its train_seconds are inflated by
# contention -- the task-3 pilot measured a 3x inflation at 10-way and the
# figure there had to be redone. This runs each arm alone on one GPU, in
# sequence, for a couple of epochs, and writes summaries under the "timing"
# log name so the analysis can pick them up separately from the sweep.

set -uo pipefail
cd "$(dirname "$0")/../compositional"

PY=${PY:-python}
GPU=${GPU:-0}
EPOCHS=${EPOCHS:-2}
ARMS=${ARMS:-"hypergraph:128:hg:1 hypergraph_1g:128:hg1g:1 tensor:128:tensor:1 strassen:128:strassen:1 standard:128:std_1L:1 standard:128:std_2L:2 standard:128:std_6L:6 tensor_ens3:84:tens3_pmatch:1"}

echo "uncontended timing pass: GPU $GPU, $EPOCHS epochs per arm, one at a time"
for spec in $ARMS; do
	IFS=':' read -r attn hidden tag layers <<< "$spec"
	echo ">>> $tag"
	CUDA_VISIBLE_DEVICES=$GPU $PY train.py \
		--task 8 --attn "$attn" --hidden "$hidden" --heads 2 --layers "$layers" \
		--batch-size 32 --epochs "$EPOCHS" --no-amp --eval-every 0 \
		--log-name timing --tag "$tag" --repl 1 > /dev/null 2>&1
done
echo "done -- summaries at losslogs/summary_*_t8_timing_r1.json"
