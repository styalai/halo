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
for seed in 2 3 5 6 7 8; do
  python tools/make_demo.py --task "pick the red cube and place it in the box" \
      --seed $seed --out /out/pick-place-s$seed.mp4 || true
done
for seed in 2 3; do
  python tools/make_demo.py --task "pick the red cube" \
      --seed $seed --out /out/pick-only-s$seed.mp4 || true
done
python tools/make_demo.py --task "put the blue cube left of the green cube, then push the yellow cube near the box" \
    --seed 3 --out /out/compound-s3.mp4 || true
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
