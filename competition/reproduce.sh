#!/usr/bin/env bash
# Reproduce the submitted model.
#
# Default: the submitted multi-turn stage from the public contract-thinking merge, then
# the judged eval. About 20 minutes on an RTX 6000 PRO.
#
#   bash competition/reproduce.sh
#
# FULL=1: all three stages from the base model - pointing (17,404 rows), contract and
# plan (3,300 rows), multi-turn (1,400 rows) - each trained and merged in turn. About
# 2.3 hours. This is the whole training recipe; the judged command is the eval.
#
#   FULL=1 bash competition/reproduce.sh
#
# Outputs: $RUN_ROOT/{<stage>-adapter,<stage>-merged,*.log,eval.json,repro_receipt.json}
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
RUN_ROOT=${RUN_ROOT:-$REPO/runs/reproduce}
MODEL_PATH=${MODEL_PATH:-$RUN_ROOT/model}
DATA_PATH=${DATA_PATH:-$RUN_ROOT/data}
STAGE1=${STAGE1:-styal/pointing-halo-contract-thinking-merged}
DATA=${DATA:-styal/Armstral-3B-pointing-multiturn}
BASE=${BASE:-mistralai/Ministral-3-3B-Reasoning-2512}
POINTING_DATA=${POINTING_DATA:-styal/pointing-merged}
CONTRACT_DATA=${CONTRACT_DATA:-styal/pointing-contract-thinking}
FULL=${FULL:-0}

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled

log() { printf '[reproduce %s] %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }

mkdir -p "$RUN_ROOT"

download_model() { # repo dir
  [[ -f "$2/config.json" ]] || { log "downloading $1 to $2"; hf download "$1" --local-dir "$2"; }
}
download_data() { # repo dir
  [[ -s "$2/halo/train.jsonl" ]] || { log "downloading $1 to $2"; hf download "$1" --repo-type dataset --local-dir "$2"; }
  prepare_data "$2"
}

prepare_data() { # dir: the older datasets carry absolute /data/ image paths
  python3 - "$1" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
for path in (root / "halo").glob("*.jsonl"):
    text = path.read_text()
    if "/data/" in text:
        path.write_text(text.replace("/data/", str(root) + "/"))
PY
}

render() { # template out model data outdir
  python3 - "$1" "$2" "$3" "$4" "$5" <<'PY'
import re, sys
from pathlib import Path
tpl, out, model, data, outdir = sys.argv[1:]
text = Path(tpl).read_text()
text = re.sub(r'^model_name_or_path:.*$', f'model_name_or_path: {model}', text, flags=re.M)
text = re.sub(r'^dataset:.*$', f'dataset: {data}', text, flags=re.M)
text = re.sub(r'^output_dir:.*$', f'output_dir: {outdir}', text, flags=re.M)
Path(out).write_text(text)
PY
}

train_stage() { # name template model data steps -> prints the merged dir
  local name=$1 tpl=$2 model=$3 data=$4 steps=$5
  local outdir=$RUN_ROOT/$name-adapter cfg=$RUN_ROOT/$name.yaml
  render "$tpl" "$cfg" "$model" "$data" "$outdir"
  log "training $name: $steps steps"
  local t0; t0=$(date +%s)
  python3 "$REPO/scripts/training/sft.py" "$cfg" --max_steps="$steps" --report_to=none \
    2>&1 | tee "$RUN_ROOT/$name.log" >&2
  local t1; t1=$(date +%s)
  echo $((t1 - t0)) > "$RUN_ROOT/$name-train.seconds"
  local adapter
  adapter=$(find "$outdir" -name adapter_model.safetensors -printf '%T@ %h\n' \
            | sort -n | tail -1 | cut -d' ' -f2-)
  [[ -n "$adapter" ]] || { echo "no adapter_model.safetensors under $outdir" >&2; exit 1; }
  log "merging $name"
  local m0; m0=$(date +%s)
  python3 "$REPO/scripts/after_training/merge_peft_adapters.py" \
    --adapter_dir "$adapter" --output_dir "$RUN_ROOT/$name-merged" \
    2>&1 | tee "$RUN_ROOT/$name-merge.log" >&2
  local m1; m1=$(date +%s)
  echo $((m1 - m0)) > "$RUN_ROOT/$name-merge.seconds"
  echo "$RUN_ROOT/$name-merged"
}

T0=$(date +%s)
if [[ "$FULL" == "1" ]]; then
  if [[ -n "${MOUNT_ROOT:-}" ]]; then
    # The datasets are mounted read-only; /data is a symlink to the stage's own set,
    # because the older rows carry absolute /data/images paths.
    BASE_MODEL=${BASE_DIR:-$RUN_ROOT/base}
    [[ -d "$BASE_MODEL" ]] || download_model "$BASE" "$BASE_MODEL"
    ln -sfn "$MOUNT_ROOT/pointing" /data
    S1=$(train_stage stage1-pointing "$REPO/arm-lab/configs/halo-sft-v3-exact.yaml" \
          "$BASE_MODEL" /data/halo/train-mix.jsonl 1744)
    ln -sfn "$MOUNT_ROOT/contract" /data
    S2=$(train_stage stage2-contract "$REPO/arm-lab/configs/halo-sft-contract-thinking.yaml" \
          "$S1" /data/halo/train.jsonl 1125)
    ln -sfn "$MOUNT_ROOT/multiturn" /data
    FINAL=$(train_stage stage3-multiturn "$REPO/arm-lab/configs/halo-sft-multiturn.yaml" \
            "$S2" /data/halo/train.jsonl 350)
  else
    download_model "$BASE" "$RUN_ROOT/base"
    download_data "$POINTING_DATA" "$RUN_ROOT/data-pointing"
    download_data "$CONTRACT_DATA" "$RUN_ROOT/data-contract"
    download_data "$DATA" "$RUN_ROOT/data-multiturn"
    S1=$(train_stage stage1-pointing "$REPO/arm-lab/configs/halo-sft-v3-exact.yaml" \
          "$RUN_ROOT/base" "$RUN_ROOT/data-pointing/halo/train-mix.jsonl" 1744)
    S2=$(train_stage stage2-contract "$REPO/arm-lab/configs/halo-sft-contract-thinking.yaml" \
          "$S1" "$RUN_ROOT/data-contract/halo/train.jsonl" 1125)
    FINAL=$(train_stage stage3-multiturn "$REPO/arm-lab/configs/halo-sft-multiturn.yaml" \
            "$S2" "$RUN_ROOT/data-multiturn/halo/train.jsonl" 350)
  fi
else
  download_model "$STAGE1" "$MODEL_PATH"
  download_data "$DATA" "$DATA_PATH"
  FINAL=$(train_stage stage3-multiturn "$REPO/arm-lab/configs/halo-sft-multiturn.yaml" \
          "$MODEL_PATH" "$DATA_PATH/halo/train.jsonl" 350)
fi

log "scoring $BASE and $FINAL"
E0=$(date +%s)
python3 "$REPO/competition/eval.py" --base "$BASE" --model "$FINAL" \
  --limit 20 --slices 3 --device cuda --out "$RUN_ROOT/eval.json" \
  2>&1 | tee "$RUN_ROOT/eval.log"
E1=$(date +%s)

python3 - "$RUN_ROOT" "$T0" "$E1" "$FULL" "$BASE" "$STAGE1" "$DATA" <<'PY'
import json, sys
from pathlib import Path
root, t0, e1, full, base, stage1, data = sys.argv[1:]
root = Path(root)

def train_state(name):
    files = sorted((root / f"{name}-adapter").rglob("trainer_state.json"))
    if not files:
        return {}
    d = json.loads(files[-1].read_text())
    hist = [h for h in d.get("log_history", []) if isinstance(h.get("loss"), (int, float))]
    return {"global_step": d.get("global_step"), "epoch": d.get("epoch"),
            "final_loss": hist[-1]["loss"] if hist else None,
            "mean_loss": round(sum(h["loss"] for h in hist) / len(hist), 6) if hist else None,
            "log_points": len(hist)}

def seconds(name, kind):
    path = root / f"{name}-{kind}.seconds"
    return int(path.read_text()) if path.exists() else None

stages = [name for name in ("stage1-pointing", "stage2-contract", "stage3-multiturn")
          if (root / f"{name}-merged").exists()]
receipt = {
    "mode": "full three-stage" if full == "1" else "submitted multi-turn stage",
    "checkpoint": "styal/Armstral-3B",
    "base": base,
    "stage1_public": stage1,
    "data": data,
    "stages": {name: {"train_seconds": seconds(name, "train"),
                      "merge_seconds": seconds(name, "merge"), **train_state(name)}
               for name in stages},
    "eval_seconds": int(e1) - int(t0) - sum((seconds(n, "train") or 0) + (seconds(n, "merge") or 0)
                                            for n in stages),
    "total_seconds": int(e1) - int(t0),
    "eval": json.loads((root / "eval.json").read_text()) if (root / "eval.json").exists() else None,
}
(root / "repro_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
print("REPRO_RECEIPT " + json.dumps(
    {"mode": receipt["mode"], "total_seconds": receipt["total_seconds"]}), flush=True)
PY

log "done: $FINAL"
echo "REPRO_DONE $FINAL"
