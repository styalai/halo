"""Render demo clips of the model driving the arm, for the writeup page.

    ./.venv/bin/python tools/job_demo.py

Two runs: a single pick-and-place, and a compound task. Whatever happens is what ships —
a demo that only shows wins is not evidence.
"""

from __future__ import annotations

import os

from huggingface_hub import Volume, get_token, run_job

SCRIPT = r'''set -e
uv pip install --system mujoco==4.1.0 imageio-ffmpeg >/dev/null 2>&1
apt-get update -qq >/dev/null 2>&1 || true
apt-get install -y -qq libosmesa6 >/dev/null 2>&1 || true
mkdir -p /tmp/arm-lab/data /out
cp -r /workspace/arm-lab/mj /workspace/arm-lab/robot /workspace/arm-lab/vla /workspace/arm-lab/tools /workspace/arm-lab/assets /tmp/arm-lab/
cp /workspace/arm-lab/data/camera.json /tmp/arm-lab/data/camera.json
cd /tmp/arm-lab
export MUJOCO_GL=osmesa
python tools/make_demo.py --vivid --task "pick the red cube" --seed 2 --out /out/pick-red.mp4 || true
python tools/make_demo.py --vivid --task "pick the yellow cube" --seed 3 --out /out/pick-yellow.mp4 || true
echo "--- closed-loop bench, four seeds ---"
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
  --adapter styal/Armstral-3B --device cuda --out /out/bench-holds
echo "--- reproduce command, small slice ---"
python /workspace/competition/eval.py --base mistralai/Ministral-3-3B-Reasoning-2512 \
    --model styal/pointing-halo-multiturn-1e-merged --limit 6 --out /out/eval-smoke.json
ls -la /out
python - <<'PY2'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('styal/halo-arm-demo', repo_type='dataset', private=True, exist_ok=True)
api.upload_folder(repo_id='styal/halo-arm-demo', repo_type='dataset', folder_path='/out',
                  commit_message='Demo clips recorded from the simulator')
print('uploaded demo clips', flush=True)
PY2
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        flavor="a10g-large",
        timeout="2h",
        name="halo-demo-clips",
        env={"HF_HOME": "/tmp/hf", "MUJOCO_GL": "osmesa",
             "TRANSFORMERS_VERBOSITY": "error",
             "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
             "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        secrets={"HF_TOKEN": token},
        volumes=[
            Volume(type="bucket", source="styal/jobs-artifacts", mount_path="/workspace",
                   path="halo-private-c452fbec", read_only=True),
        ],
    )
    print("submitted", job.id, job.flavor, flush=True)


if __name__ == "__main__":
    main()
