#!/usr/bin/env bash
# One-command reproduction of the submitted multi-turn adapter and its judged eval.
#
# Trains the multi-turn stage from the public contract-thinking merge, merges the adapter,
# and scores the base model and the reproduced merge with competition/eval.py. Every input
# is public and downloaded here; nothing host-specific is hardcoded.
#
#   bash competition/reproduce.sh
#   RUN_ROOT=./runs/repro MODEL_PATH=./models/stage1 bash competition/reproduce.sh
#
# Outputs: $RUN_ROOT/{sft.yaml,adapter,merged,train.log,merge.log,eval.log,eval.json,
#                    repro_receipt.json}
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
RUN_ROOT=${RUN_ROOT:-$REPO/runs/reproduce}
MODEL_PATH=${MODEL_PATH:-$RUN_ROOT/model}
DATA_PATH=${DATA_PATH:-$RUN_ROOT/data}
STAGE1=${STAGE1:-styal/pointing-halo-contract-thinking-merged}
DATA=${DATA:-styal/Armstral-3B-pointing-multiturn}
BASE=${BASE:-mistralai/Ministral-3-3B-Reasoning-2512}

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled

log() { printf '[reproduce %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

mkdir -p "$RUN_ROOT" "$MODEL_PATH" "$DATA_PATH"

if [[ ! -f "$MODEL_PATH/config.json" ]]; then
  log "downloading $STAGE1 to $MODEL_PATH"
  hf download "$STAGE1" --local-dir "$MODEL_PATH"
fi
if [[ ! -s "$DATA_PATH/halo/train.jsonl" ]]; then
  log "downloading $DATA to $DATA_PATH"
  hf download "$DATA" --repo-type dataset --local-dir "$DATA_PATH"
fi

CFG=$RUN_ROOT/sft.yaml
python3 - "$REPO/arm-lab/configs/halo-sft-multiturn.yaml" "$CFG" \
  "$MODEL_PATH" "$DATA_PATH/halo/train.jsonl" "$RUN_ROOT/adapter" <<'PY'
import sys
from pathlib import Path
tpl, out, model, data, outdir = sys.argv[1:]
text = Path(tpl).read_text()
text = text.replace("model_name_or_path: /tmp/merged", f"model_name_or_path: {model}")
text = text.replace("dataset: /data/halo/train.jsonl", f"dataset: {data}")
text = text.replace("output_dir: /outputs/sft-multiturn", f"output_dir: {outdir}")
Path(out).write_text(text)
PY

T0=$(date +%s)
log "training the multi-turn adapter: 1,400 rows, 350 steps"
python3 "$REPO/scripts/training/sft.py" "$CFG" --max_steps=350 --report_to=none \
  2>&1 | tee "$RUN_ROOT/train.log"
T1=$(date +%s)

ADAPTER=$(find "$RUN_ROOT/adapter" -name adapter_model.safetensors -printf '%T@ %h\n' \
          | sort -n | tail -1 | cut -d' ' -f2-)
[[ -n "$ADAPTER" ]] || { echo "no adapter_model.safetensors under $RUN_ROOT/adapter" >&2; exit 1; }
log "merging $ADAPTER"
python3 "$REPO/scripts/after_training/merge_peft_adapters.py" \
  --adapter_dir "$ADAPTER" --output_dir "$RUN_ROOT/merged" 2>&1 | tee "$RUN_ROOT/merge.log"
T2=$(date +%s)

log "scoring $BASE and the reproduced merge"
python3 "$REPO/competition/eval.py" --base "$BASE" --model "$RUN_ROOT/merged" \
  --limit 20 --slices 3 --device cuda --out "$RUN_ROOT/eval.json" \
  2>&1 | tee "$RUN_ROOT/eval.log"
T3=$(date +%s)

python3 - "$RUN_ROOT" "$T0" "$T1" "$T2" "$T3" "$STAGE1" "$DATA" <<'PY'
import json, sys
from pathlib import Path
root, t0, t1, t2, t3, stage1, data = sys.argv[1:]
root = Path(root)

def train_state():
    files = sorted(root.rglob("trainer_state.json"))
    if not files:
        return None
    d = json.loads(files[-1].read_text())
    hist = [h for h in d.get("log_history", []) if isinstance(h.get("loss"), (int, float))]
    return {"global_step": d.get("global_step"), "epoch": d.get("epoch"),
            "final_loss": hist[-1]["loss"] if hist else None,
            "mean_loss": round(sum(h["loss"] for h in hist) / len(hist), 6) if hist else None,
            "log_points": len(hist)}

receipt = {
    "stage": "multi-turn from the public contract-thinking merge",
    "checkpoint": "styal/Armstral-3B",
    "stage1": stage1,
    "data": data,
    "train_seconds": int(t1) - int(t0),
    "merge_seconds": int(t2) - int(t1),
    "eval_seconds": int(t3) - int(t2),
    "total_seconds": int(t3) - int(t0),
    "train": train_state(),
    "eval": json.loads((root / "eval.json").read_text()) if (root / "eval.json").exists() else None,
}
(root / "repro_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
print("REPRO_RECEIPT " + json.dumps(
    {k: receipt[k] for k in ("train_seconds", "merge_seconds", "eval_seconds", "total_seconds")}),
    flush=True)
PY

log "done: $RUN_ROOT/merged"
echo "REPRO_DONE $RUN_ROOT/merged"
