"""Measure the two-stage zoom and bench four seeds with the place calibration.

Two independent questions in one job: does re-pointing in a 320 pixel crop halve the pixel
error, and does the closed-loop score hold up on 96 tasks instead of 44.

    ./.venv/bin/python tools/job_zoom_bench.py

Same flavor and lab count as the 34/44 baseline, because a bench number is only comparable
when the machine is the same.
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
echo "--- two stage zoom ---"
python tools/eval_zoom.py --data /data --model /tmp/one --limit 120 --window 320 --batch 4 --out /results/zoom-320
echo "--- bench, four seeds, place calibration on ---"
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
  --adapter /tmp/one --device cuda --out /results/bench-1e-4seed
python - <<'PY2'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('styal/pointing-multiturn-zoom', repo_type='dataset', private=True, exist_ok=True)
api.upload_folder(repo_id='styal/pointing-multiturn-zoom', repo_type='dataset',
                  folder_path='/results',
                  commit_message='Two-stage zoom eval and a four-seed bench with the place calibration')
print('uploaded zoom and bench results', flush=True)
PY2
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        flavor="rtx-pro-6000",
        timeout="4h",
        name="halo-zoom-bench",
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
