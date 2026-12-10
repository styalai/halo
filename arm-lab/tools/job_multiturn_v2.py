"""Train on the relational v2 mix, pick the better checkpoint, then bench it.

    ./.venv/bin/python tools/job_multiturn_v2.py

The two-epoch run saves at step 250 and step 500. Both are scored on the v2 validation
set, the better one is then checked against the old validation set for regression, and only
that one is benched — four seeds per model costs more than the training.
"""

from __future__ import annotations

import os

from huggingface_hub import Volume, get_token, run_job

BASE = "styal/pointing-halo-multiturn-1e-merged"

SCRIPT = r'''set -e
uv pip install --system mujoco==4.1.0 >/dev/null 2>&1
apt-get update -qq >/dev/null 2>&1 || true
apt-get install -y -qq libosmesa6 >/dev/null 2>&1 || true
mkdir -p /tmp/arm-lab/data /results
cp -r /workspace/arm-lab/mj /workspace/arm-lab/robot /workspace/arm-lab/vla /workspace/arm-lab/tools /workspace/arm-lab/assets /tmp/arm-lab/
cp /workspace/arm-lab/data/camera.json /tmp/arm-lab/data/camera.json
cd /tmp/arm-lab
hf download styal/pointing-halo-multiturn-1e-merged --local-dir /tmp/merged
echo "--- training on the relational mix ---"
halo launch sft /workspace/arm-lab/configs/halo-sft-multiturn.yaml -- --max_steps=500 --save_steps=250 --report_to=none
echo "--- merging ---"
python /workspace/scripts/after_training/merge_peft_adapters.py --adapter_dir /outputs/sft-multiturn/checkpoint-250 --output_dir /tmp/v2-1e
python /workspace/scripts/after_training/merge_peft_adapters.py --adapter_dir /outputs/sft-multiturn/checkpoint-500 --output_dir /tmp/v2-2e
echo "--- uploading weights before any eval ---"
python - <<'PY2'
from huggingface_hub import HfApi
from tools.hf_upload import upload_model_folder
api = HfApi()
base = 'styal/pointing-halo-multiturn-1e-merged'
for name, folder in (('1e', '/outputs/sft-multiturn/checkpoint-250'),
                     ('2e', '/outputs/sft-multiturn/checkpoint-500')):
    upload_model_folder(api, f'styal/pointing-halo-multiturn-v2-{name}', folder, base=base,
                        title=f'Relational multi-turn adapter ({name})',
                        description='Trained on the v2 mix, where relational placement is '
                                    'the majority of the episodes and gaps run 5 to 16 cm.',
                        private=True)
for name, folder in (('1e', '/tmp/v2-1e'), ('2e', '/tmp/v2-2e')):
    upload_model_folder(api, f'styal/pointing-halo-multiturn-v2-{name}-merged', folder,
                        base=base, title=f'Relational multi-turn merged model ({name})',
                        description='The v2 relational adapter merged into the one-epoch '
                                    'multi-turn model.',
                        private=True, library='transformers')
print('uploaded v2 weights', flush=True)
PY2
echo "--- v2 validation, all three ---"
python tools/eval_multiturn.py --data /data --model /tmp/merged --limit 150 --batch 4 --out /results/v2-base
python tools/eval_multiturn.py --data /data --model /tmp/v2-1e --limit 150 --batch 4 --out /results/v2-1e
python tools/eval_multiturn.py --data /data --model /tmp/v2-2e --limit 150 --batch 4 --out /results/v2-2e
BEST=$(python - <<'PY2'
import json
best, score = None, None
for name, path in (('1e', '/results/v2-1e/result.json'), ('2e', '/results/v2-2e/result.json')):
    t = json.load(open(path))['summary']['total']
    key = (t['sequence_match_pct'], -t['pixel_mean'])
    if score is None or key > score:
        best, score = (name, f'/tmp/v2-{name}'), key
open('/results/best.txt', 'w').write(f'{best[0]} {best[1]}\n')
print(best[1])
PY2
)
echo "best checkpoint: $BEST"
echo "--- regression check on the old validation set ---"
python tools/eval_multiturn.py --data /v1 --model /tmp/merged --limit 120 --batch 4 --out /results/v1-base
python tools/eval_multiturn.py --data /v1 --model "$BEST" --limit 120 --batch 4 --out /results/v1-best
echo "--- replay on v2 ---"
python tools/replay_multiturn.py --data /data --model /tmp/merged --limit 24 --out /results/replay-v2-base
python tools/replay_multiturn.py --data /data --model "$BEST" --limit 24 --out /results/replay-v2-best
echo "--- bench, four seeds, best checkpoint ---"
export MUJOCO_GL=osmesa
for port in 8092 8093 8094 8095 8096 8097 8098 8099; do
  ARM_LAB_LOCK=/tmp/arm_lab_$port.pid python tools/calib_lab.py --port $port --seed 2 > /tmp/lab-$port.log 2>&1 &
done
ready=0
for i in $(seq 1 300); do
  ready=1
  for port in 8092 8093 8094 8095 8096 8097 8098 8099; do
    if ! curl -sS --max-time 1 http://127.0.0.1:$port/state >/dev/null 2>&1; then ready=0; fi
  done
  if [ "$ready" = "1" ]; then break; fi
  sleep 1
done
python tools/test_contract.py --seeds 2,3,4,8 --batch 16 \
  --labs http://127.0.0.1:8092,http://127.0.0.1:8093,http://127.0.0.1:8094,http://127.0.0.1:8095,http://127.0.0.1:8096,http://127.0.0.1:8097,http://127.0.0.1:8098,http://127.0.0.1:8099 \
  --adapter "$BEST" --device cuda --out /results/bench-v2
python - <<'PY2'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('styal/pointing-multiturn-v2-results', repo_type='dataset', private=True, exist_ok=True)
api.upload_folder(repo_id='styal/pointing-multiturn-v2-results', repo_type='dataset',
                  folder_path='/results', commit_message='Relational v2: training, evaluations and four-seed bench')
print('uploaded v2 results', flush=True)
PY2
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        flavor="rtx-pro-6000",
        timeout="5h",
        name="halo-multiturn-v2",
        env={"HF_HOME": "/tmp/hf", "MUJOCO_GL": "osmesa",
             "TRANSFORMERS_VERBOSITY": "error",
             "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
             "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        secrets={"HF_TOKEN": token},
        volumes=[
            Volume(type="bucket", source="styal/jobs-artifacts", mount_path="/workspace",
                   path="halo-private-c452fbec", read_only=True),
            Volume(type="dataset", source="styal/pointing-contract-multiturn-v2",
                   mount_path="/data", read_only=True),
            Volume(type="dataset", source="styal/pointing-contract-multiturn",
                   mount_path="/v1", read_only=True),
        ],
    )
    print("submitted", job.id, job.flavor, flush=True)


if __name__ == "__main__":
    main()
