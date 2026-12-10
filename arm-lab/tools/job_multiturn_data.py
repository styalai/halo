"""Submit the CPU-only multi-turn dataset build, then its token-length preflight.

    ./.venv/bin/python tools/job_multiturn_data.py

No GPU is used: this is MuJoCo rendering plus a tokenizer check. The dataset is uploaded
before the preflight so a failed gate never costs the whole build again.
"""

from __future__ import annotations

import os

from huggingface_hub import Volume, get_token, run_job

SCRIPT = r'''set -e
uv pip install --system mujoco==4.1.0 >/dev/null 2>&1
apt-get update -qq >/dev/null 2>&1 || true
apt-get install -y -qq libosmesa6 >/dev/null 2>&1 || true
mkdir -p /tmp/arm-lab/data /output
cp -r /workspace/arm-lab/mj /workspace/arm-lab/robot /workspace/arm-lab/vla /workspace/arm-lab/tools /workspace/arm-lab/assets /tmp/arm-lab/
cp /workspace/arm-lab/data/camera.json /tmp/arm-lab/data/camera.json
cd /tmp/arm-lab
export MUJOCO_GL=osmesa
echo "cpus $(nproc)"
python tools/build_multiturn.py --out /output --replay-data /replay \
    --train-episodes 1600 --validation-episodes 150 --replay-rows 400
python - <<'PY2'
from huggingface_hub import HfApi
api=HfApi()
api.create_repo('styal/pointing-contract-multiturn-v2',repo_type='dataset',private=True,exist_ok=True)
api.upload_folder(repo_id='styal/pointing-contract-multiturn-v2',repo_type='dataset',folder_path='/output',commit_message='Relational placement majority, wider gaps and more phrases')
print('uploaded multiturn dataset',flush=True)
PY2
python tools/check_multiturn.py --data /output --model styal/pointing-halo-contract-thinking-merged --split train --max-length 4096 --out /output/preflight-train.json
python tools/check_multiturn.py --data /output --model styal/pointing-halo-contract-thinking-merged --split validation --max-length 4096 --out /output/preflight-validation.json
python - <<'PY2'
from huggingface_hub import HfApi
api=HfApi()
api.upload_folder(repo_id='styal/pointing-contract-multiturn-v2',repo_type='dataset',folder_path='/output',commit_message='Token-length preflight for both splits')
print('uploaded preflight',flush=True)
PY2
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        flavor="cpu-upgrade",
        timeout="4h",
        name="halo-multiturn-data-cpu",
        env={"HF_HOME": "/tmp/hf", "MUJOCO_GL": "osmesa",
             "TRANSFORMERS_VERBOSITY": "error", "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        secrets={"HF_TOKEN": token},
        volumes=[
            Volume(type="bucket", source="styal/jobs-artifacts", mount_path="/workspace",
                   path="halo-private-c452fbec", read_only=True),
            Volume(type="dataset", source="styal/pointing-contract-thinking",
                   mount_path="/replay", read_only=True),
        ],
    )
    print("submitted", job.id, job.flavor, flush=True)


if __name__ == "__main__":
    main()
