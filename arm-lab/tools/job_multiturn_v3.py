"""Build a data copy that does not state the hold, train on it, then re-measure.

The measurement says the model answers `pick` whether or not a cube is in the jaws: it
reads `Last command: holding the ...`, it does not look. v3 rewrites that sentence to
`the jaws are closed`, keeps the images and the measured joints, and retrains. If the model
then answers differently with a cube in the jaws, it is looking.

    ./.venv/bin/python tools/job_multiturn_v3.py
"""

from __future__ import annotations

import os

from huggingface_hub import Volume, get_token, run_job

BASE = "styal/pointing-halo-multiturn-1e-merged"

SCRIPT = r'''set -e
uv pip install --system mujoco==4.1.0 >/dev/null 2>&1
apt-get update -qq >/dev/null 2>&1 || true
apt-get install -y -qq libosmesa6 >/dev/null 2>&1 || true
mkdir -p /tmp/arm-lab/data /output/halo /results
cp -r /workspace/arm-lab/mj /workspace/arm-lab/robot /workspace/arm-lab/vla /workspace/arm-lab/tools /workspace/arm-lab/assets /tmp/arm-lab/
cp /workspace/arm-lab/data/camera.json /tmp/arm-lab/data/camera.json
cd /tmp/arm-lab
export MUJOCO_GL=osmesa
echo "--- strip the hold claim from both splits ---"
python tools/strip_holding.py --rows /src/halo/train.jsonl --out /output/halo/train.jsonl
python tools/strip_holding.py --rows /src/halo/validation.jsonl --out /output/halo/validation.jsonl
cp /src/dataset.json /output/dataset.json || true
cp /src/README.md /output/README.md || true
python - <<'PY2'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('styal/pointing-contract-multiturn-v3', repo_type='dataset', private=True, exist_ok=True)
api.upload_folder(repo_id='styal/pointing-contract-multiturn-v3', repo_type='dataset',
                  folder_path='/output',
                  commit_message='The hold is no longer stated: the jaws line replaces it')
print('uploaded v3 data', flush=True)
PY2
echo "--- train on v3 ---"
hf download styal/pointing-halo-multiturn-1e-merged --local-dir /tmp/merged
halo launch sft /workspace/arm-lab/configs/halo-sft-multiturn.yaml -- --max_steps=500 --save_steps=250 --report_to=none
echo "--- merge and upload before evaluating ---"
python /workspace/scripts/after_training/merge_peft_adapters.py --adapter_dir /outputs/sft-multiturn/checkpoint-250 --output_dir /tmp/v3-1e
python /workspace/scripts/after_training/merge_peft_adapters.py --adapter_dir /outputs/sft-multiturn/checkpoint-500 --output_dir /tmp/v3-2e
python - <<'PY2'
from huggingface_hub import HfApi
from tools.hf_upload import upload_model_folder
api = HfApi()
base = 'styal/pointing-halo-multiturn-1e-merged'
for name, folder in (('1e', '/outputs/sft-multiturn/checkpoint-250'),
                     ('2e', '/outputs/sft-multiturn/checkpoint-500')):
    upload_model_folder(api, f'styal/pointing-halo-multiturn-v3-{name}', folder, base=base,
                        title=f'Vision-grounded hold adapter ({name})',
                        description='Trained where the hold is not stated in the text, so '
                                    'the jaws have to be read from the picture.',
                        private=True)
for name, folder in (('1e', '/tmp/v3-1e'), ('2e', '/tmp/v3-2e')):
    upload_model_folder(api, f'styal/pointing-halo-multiturn-v3-{name}-merged', folder,
                        base=base, title=f'Vision-grounded hold merged ({name})',
                        description='Merged model trained without a hold sentence.',
                        private=True, library='transformers')
print('uploaded v3 weights', flush=True)
PY2
echo "--- can it see the hold now? ---"
python tools/eval_holding.py --model /tmp/v3-1e --seeds 2,3,4,8 --out /results/holding-v3-1e
python tools/eval_holding.py --model /tmp/v3-2e --seeds 2,3,4,8 --out /results/holding-v3-2e
echo "--- multiturn on the v3 validation split ---"
python tools/eval_multiturn.py --data /output --model /tmp/v3-1e --limit 150 --batch 4 --out /results/v3-1e
python tools/eval_multiturn.py --data /output --model /tmp/v3-2e --limit 150 --batch 4 --out /results/v3-2e
echo "--- closed loop bench on the better hold model ---"
BEST=$(python - <<'PY2'
import json
def score(path):
    d = json.load(open(path))
    return (d['blind_accuracy_pct'], d['holding_answered_place_pct'])
a, b = score('/results/holding-v3-1e/result.json'), score('/results/holding-v3-2e/result.json')
best = '/tmp/v3-2e' if b >= a else '/tmp/v3-1e'
open('/results/best.txt', 'w').write(best + '\n')
print(best)
PY2
)
echo "bench on $BEST"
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
  --adapter "$BEST" --device cuda --out /results/bench-v3
python - <<'PY2'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('styal/pointing-multiturn-v3-results', repo_type='dataset', private=True, exist_ok=True)
api.upload_folder(repo_id='styal/pointing-multiturn-v3-results', repo_type='dataset',
                  folder_path='/results', commit_message='Vision-grounded hold: check, eval and bench')
print('uploaded v3 results', flush=True)
PY2
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        flavor="rtx-pro-6000",
        timeout="5h",
        name="halo-multiturn-v3",
        env={"HF_HOME": "/tmp/hf", "MUJOCO_GL": "osmesa",
             "TRANSFORMERS_VERBOSITY": "error",
             "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
             "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        secrets={"HF_TOKEN": token},
        volumes=[
            Volume(type="bucket", source="styal/jobs-artifacts", mount_path="/workspace",
                   path="halo-private-c452fbec", read_only=True),
            Volume(type="dataset", source="styal/pointing-contract-multiturn-v2",
                   mount_path="/src", read_only=True),
        ],
    )
    print("submitted", job.id, job.flavor, flush=True)


if __name__ == "__main__":
    main()
