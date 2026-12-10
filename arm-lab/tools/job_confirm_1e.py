"""Confirm the one-epoch multi-turn model on the full validation set and the bench.

The 40-episode eval is a small sample. This scores all 120 held-out episodes against the
base model, then runs the closed-loop bench on seeds 2 and 8 so the planning gain is
checked against the controller it will actually drive.

    ./.venv/bin/python tools/job_confirm_1e.py
"""

from __future__ import annotations

import os

from huggingface_hub import Volume, get_token, run_job

SCRIPT = r'''set -e
uv pip install --system mujoco==4.1.0 >/dev/null 2>&1
apt-get update -qq >/dev/null 2>&1 || true
apt-get install -y -qq libosmesa6 >/dev/null 2>&1 || true
mkdir -p /tmp/arm-lab/data /results
cp -r /workspace/arm-lab/mj /workspace/arm-lab/robot /workspace/arm-lab/vla /workspace/arm-lab/tools /workspace/arm-lab/assets /tmp/arm-lab/
cp /workspace/arm-lab/data/camera.json /tmp/arm-lab/data/camera.json
cd /tmp/arm-lab
hf download styal/pointing-halo-multiturn-1e-merged --local-dir /tmp/one
echo "--- full validation, base ---"
python tools/eval_multiturn.py --data /data --model styal/pointing-halo-contract-thinking-merged --limit 120 --batch 4 --out /results/multiturn-base-120
echo "--- full validation, one epoch ---"
python tools/eval_multiturn.py --data /data --model /tmp/one --limit 120 --batch 4 --out /results/multiturn-1e-120
echo "--- replay, base and one epoch ---"
python tools/replay_multiturn.py --data /data --model styal/pointing-halo-contract-thinking-merged --limit 24 --out /results/replay-base-24
python tools/replay_multiturn.py --data /data --model /tmp/one --limit 24 --out /results/replay-1e-24
echo "--- closed-loop bench ---"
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
python tools/test_contract.py --seeds 2,8 --batch 16 \
  --labs http://127.0.0.1:8092,http://127.0.0.1:8093,http://127.0.0.1:8094,http://127.0.0.1:8095,http://127.0.0.1:8096,http://127.0.0.1:8097,http://127.0.0.1:8098,http://127.0.0.1:8099 \
  --adapter /tmp/one --device cuda --out /results/bench-1e
python - <<'PY2'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('styal/pointing-multiturn-confirm', repo_type='dataset', private=True, exist_ok=True)
api.upload_folder(repo_id='styal/pointing-multiturn-confirm', repo_type='dataset',
                  folder_path='/results',
                  commit_message='Full 120-episode validation, 24-episode replay and the closed-loop bench for the one-epoch model')
print('uploaded confirmation results', flush=True)
PY2
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        flavor="rtx-pro-6000",
        timeout="4h",
        name="halo-multiturn-confirm",
        env={"HF_HOME": "/tmp/hf", "MUJOCO_GL": "osmesa",
             "TRANSFORMERS_VERBOSITY": "error",
             "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
             "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        secrets={"HF_TOKEN": token},
        volumes=[
            Volume(type="bucket", source="styal/jobs-artifacts", mount_path="/workspace",
                   path="halo-private-c452fbec", read_only=True),
            Volume(type="dataset", source="styal/pointing-contract-multiturn",
                   mount_path="/data", read_only=True),
        ],
    )
    print("submitted", job.id, job.flavor, flush=True)


if __name__ == "__main__":
    main()
