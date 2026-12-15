#!/usr/bin/bash

set -uo pipefail   # no -e: we don't want one failing child to kill a parallel batch

cd "$(dirname "$0")"

PY=${PY:-python}

BATCH_SIZE=32
EPOCHS=10
LOG_NAME="comparison"
NREPL=3
HIDDEN=256
HEADS=8
PARALLEL=0
MAX_PARALLEL=0   # 0 = no cap (background all at once when --parallel is set)
LAYERS=""
EVAL_EVERY=0
EVAL_BATCHES=64
NO_AMP=0
EMBED=""
ATTNS="hypergraph,hypergraph_scatter,tree,strassen,tensor"
TASKS="3,4,7"

while [[ "$#" -gt 0 ]]; do
	case $1 in
		--log-name)    LOG_NAME="$2"; shift ;;
		--nrepl)       NREPL="$2"; shift ;;
		--epochs)      EPOCHS="$2"; shift ;;
		--batch-size)  BATCH_SIZE="$2"; shift ;;
		--hidden)      HIDDEN="$2"; shift ;;
		--heads)       HEADS="$2"; shift ;;
		--attns)       ATTNS="$2"; shift ;;
		--tasks)       TASKS="$2"; shift ;;
		--layers)      LAYERS="$2"; shift ;;
		--eval-every)  EVAL_EVERY="$2"; shift ;;
		--eval-batches) EVAL_BATCHES="$2"; shift ;;
		--no-amp)      NO_AMP=1 ;;
		--embed)       EMBED="$2"; shift ;;
		--parallel)    PARALLEL=1 ;;
		--max-parallel) MAX_PARALLEL="$2"; PARALLEL=1; shift ;;
		-h|--help)
			cat <<EOF
Usage: $0 [options]
  --log-name STR    Tag appended to losslog filenames (default: $LOG_NAME)
  --nrepl    INT    Number of replicates per (attn, task) cell (default: $NREPL)
  --epochs   INT    Epochs per run (default: $EPOCHS)
  --batch-size INT  Batch size (default: $BATCH_SIZE)
  --hidden   INT    Hidden dim (default: $HIDDEN)
  --heads    INT    Number of attention heads (default: $HEADS)
  --attns    CSV    Comma-separated attn impls (default: $ATTNS). Each entry
                    may be impl[:hidden[:tag[:layers]]] to override the sweep
                    width, the losslog tag and the depth per arm, e.g.
                    tensor_ens3:48:a3_pmatch or standard:128:std_6L:6
  --layers   INT    Fixed layer count for every arm (disables the 3/6 rule)
  --eval-every INT  Validate every N steps (0 = only at the end)
  --eval-batches INT Validation batches per periodic eval (default: $EVAL_BATCHES)
  --no-amp          Train in full fp32
  --embed    STR    Task 8 input: theoretical (default), scaled, or raw
  --tasks    CSV    Comma-separated task ids (default: $TASKS)
  --parallel        Within each task, launch all (attn x replicate) cells
                    concurrently in the background, then wait before moving
                    to the next task. Outputs are line-prefixed for clarity.
  --max-parallel N  Throttle parallel mode to at most N concurrent runs at a
                    time (default 0 = no cap). Use to avoid CPU-RAM OOM when
                    each process needs hundreds of MB just to load the dataset.
                    Implies --parallel.
EOF
			exit 0 ;;
		*) echo "Unknown parameter: $1"; exit 1 ;;
	esac
	shift
done

IFS=',' read -ra ATTN_ARR <<< "$ATTNS"
IFS=',' read -ra TASK_ARR <<< "$TASKS"

N_GPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
N_GPUS=$(( N_GPUS < 1 ? 1 : N_GPUS ))

echo "===================================================================="
echo "comparison sweep:"
echo "  attns:      ${ATTN_ARR[*]}"
echo "  tasks:      ${TASK_ARR[*]}"
echo "  replicates: 1..$NREPL"
echo "  hidden:     $HIDDEN  heads: $HEADS"
echo "  epochs:     $EPOCHS  batch_size: $BATCH_SIZE"
echo "  log-name:   $LOG_NAME"
echo "  parallel:   $PARALLEL  (max concurrent: $MAX_PARALLEL, 0=uncapped)"
echo "  losslogs -> $(pwd)/losslogs/"
echo "===================================================================="

run_one() {
	local spec="$1" task="$2" r="$3"
	local attn hidden tag layers
	IFS=':' read -r attn hidden tag layers <<< "$spec"
	local extra=()
	[[ -n "${tag:-}" ]] && extra+=(--tag "$tag")
	# a per-arm depth beats the sweep-wide --layers, so one sweep can hold
	# 1-layer cubic arms next to a 6-layer standard-attention control
	if [[ -n "${layers:-}" ]]; then
		extra+=(--layers "$layers")
	elif [[ -n "$LAYERS" ]]; then
		extra+=(--layers "$LAYERS")
	fi
	[[ "$NO_AMP" == "1" ]] && extra+=(--no-amp)
	[[ -n "$EMBED" ]] && extra+=(--embed "$EMBED")
	$PY train.py \
		--batch-size "$BATCH_SIZE" \
		--epochs "$EPOCHS" \
		--hidden "${hidden:-$HIDDEN}" \
		--heads "$HEADS" \
		--attn "$attn" \
		--task "$task" \
		--log-name "$LOG_NAME" \
		--eval-every "$EVAL_EVERY" \
		--eval-batches "$EVAL_BATCHES" \
		--repl "$r" "${extra[@]}"
}

trap 'echo "[run_comparison] caught SIGINT, killing background jobs"; kill 0 2>/dev/null; exit 130' INT TERM

if [[ "$PARALLEL" == "1" ]]; then
	for task in "${TASK_ARR[@]}"; do
		echo ""
		if [[ "$MAX_PARALLEL" -gt 0 ]]; then
			echo "==== task $task: ${#ATTN_ARR[@]} attns x $NREPL replicates, throttled to $MAX_PARALLEL concurrent ===="
		else
			echo "==== task $task: launching ${#ATTN_ARR[@]} attns x $NREPL replicates concurrently ===="
		fi
		running=0
		job_idx=0
		for attn in "${ATTN_ARR[@]}"; do
			for r in $(seq 1 "$NREPL"); do
				tag="t${task}_${attn//:/_}_r${r}"
				gpu=$(( job_idx % N_GPUS ))
				echo ">>> backgrounding $tag (GPU $gpu)"
				( CUDA_VISIBLE_DEVICES=$gpu run_one "$attn" "$task" "$r" 2>&1 | sed -u "s|^|[$tag] |" ) &
				running=$((running + 1))
				job_idx=$((job_idx + 1))
				if [[ "$MAX_PARALLEL" -gt 0 ]] && [[ "$running" -ge "$MAX_PARALLEL" ]]; then
					wait -n
					running=$((running - 1))
				fi
			done
		done
		wait
		echo "==== task $task: all parallel runs complete ===="
	done
else
	job_idx=0
	for r in $(seq 1 "$NREPL"); do
		for task in "${TASK_ARR[@]}"; do
			for attn in "${ATTN_ARR[@]}"; do
				gpu=$(( job_idx % N_GPUS ))
				echo ""
				echo ">>> attn=$attn  task=$task  repl=$r  log=$LOG_NAME  GPU=$gpu"
				CUDA_VISIBLE_DEVICES=$gpu run_one "$attn" "$task" "$r"
				job_idx=$((job_idx + 1))
			done
		done
	done
fi

echo ""
echo "===================================================================="
echo "sweep complete. logs in $(pwd)/losslogs/"
echo "===================================================================="
