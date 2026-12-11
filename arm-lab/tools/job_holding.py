"""Measure whether the model can tell a held cube from an empty gripper, from the picture.

    ./.venv/bin/python tools/job_holding.py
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
export MUJOCO_GL=osmesa
echo "--- current model ---"
python tools/eval_holding.py --model styal/pointing-halo-multiturn-1e-merged \
    --seeds 2,3,4,8 --out /results/holding-1e
echo "--- pre-multiturn base ---"
python tools/eval_holding.py --model styal/pointing-halo-contract-thinking-merged \
    --seeds 2,3,4,8 --out /results/holding-base
python - <<'PY2'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('styal/pointing-holding-check', repo_type='dataset', private=True, exist_ok=True)
api.upload_folder(repo_id='styal/pointing-holding-check', repo_type='dataset',
                  folder_path='/results',
                  commit_message='Can the model see a cube in the jaws, with the state line silent')
print('uploaded holding results', flush=True)
PY2
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        flavor="rtx-pro-6000",
        timeout="2h",
        name="halo-holding-check",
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
