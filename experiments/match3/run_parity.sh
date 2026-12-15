#!/usr/bin/bash
# Match3 inside the Strassen Attention paper's model stack.
#
# Two stages, and the order matters. The gate runs only the paper's own
# mechanisms; if it does not reproduce their qualitative ordering (standard
# fails, both triple mechanisms succeed) then the harness is wrong and any
# hypergraph number it produces is meaningless. Only once the gate passes is
# there any point running the hypergraph arms.

set -uo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
ATTNS="standard,smarter,third_order"
SEEDS="0,1,2,3,4,5,6,7"
EPOCHS=500
MICRO=250
BATCH=2500
MAX_PARALLEL=8
OUT_DIR="runs/parity"
EXTRA=""

while [[ "$#" -gt 0 ]]; do
	case $1 in
		--attns)        ATTNS="$2"; shift ;;
		--seeds)        SEEDS="$2"; shift ;;
		--epochs)       EPOCHS="$2"; shift ;;
		--micro-batch)  MICRO="$2"; shift ;;
		--batch-size)   BATCH="$2"; shift ;;
		--max-parallel) MAX_PARALLEL="$2"; shift ;;
		--out-dir)      OUT_DIR="$2"; shift ;;
		--extra)        EXTRA="$2"; shift ;;
		-h|--help)
			cat <<EOF
Usage: $0 [options]
  --attns    CSV  paper's own: standard, smarter (Strassen), third_order
                  att3ntion's: att3_hypergraph, att3_hypergraph_1g,
                  att3_tensor, att3_strassen, att3_standard
                  (default: $ATTNS -- the gate)
  --seeds    CSV  indices into the paper's seed list (default: $SEEDS)
  --epochs   INT  default $EPOCHS
  --micro-batch INT  sequences per forward; the effective batch is held at
                  --batch-size by gradient accumulation (default: $MICRO)
  --max-parallel INT concurrent runs, one per GPU (default: $MAX_PARALLEL)
  --out-dir  DIR  default $OUT_DIR
  --extra    STR  extra flags passed through to parity/train.py
EOF
			exit 0 ;;
		*) echo "Unknown parameter: $1"; exit 1 ;;
	esac
	shift
done

IFS=',' read -ra ATTN_ARR <<< "$ATTNS"
IFS=',' read -ra SEED_ARR <<< "$SEEDS"
N_GPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
N_GPUS=$(( N_GPUS < 1 ? 1 : N_GPUS ))
mkdir -p "$OUT_DIR"

echo "===================================================================="
echo "match3 parity sweep"
echo "  attns:   ${ATTN_ARR[*]}"
echo "  seeds:   ${SEED_ARR[*]}  (indices into 42,23,54,96,12,48,67,33)"
echo "  epochs:  $EPOCHS   effective batch: $BATCH   micro: $MICRO"
echo "  gpus:    $N_GPUS   max concurrent: $MAX_PARALLEL"
echo "  out:     $(pwd)/$OUT_DIR"
echo "===================================================================="

trap 'echo "[run_parity] caught SIGINT, killing background jobs"; kill 0 2>/dev/null; exit 130' INT TERM

running=0
job_idx=0
for attn in "${ATTN_ARR[@]}"; do
	for s in "${SEED_ARR[@]}"; do
		gpu=$(( job_idx % N_GPUS ))
		tag="${attn}_s${s}"
		echo ">>> $tag (GPU $gpu)"
		(
			CUDA_VISIBLE_DEVICES=$gpu $PY parity/train.py \
				--attn "$attn" --seed-index "$s" --epochs "$EPOCHS" \
				--micro-batch "$MICRO" --batch-size "$BATCH" \
				--out-dir "$OUT_DIR" $EXTRA 2>&1 | sed -u "s|^|[$tag] |"
		) > "$OUT_DIR/$tag.log" 2>&1 &
		running=$((running + 1))
		job_idx=$((job_idx + 1))
		if [[ "$running" -ge "$MAX_PARALLEL" ]]; then
			wait -n
			running=$((running - 1))
		fi
	done
done
wait
echo "==== parity sweep complete: $(pwd)/$OUT_DIR ===="
