"""Run the three-turn pick loop on a cheap GPU.

    ./.venv/bin/python tools/job_multiturn_pick.py
"""

from __future__ import annotations

import os

from huggingface_hub import Volume, get_token, run_job

CODE = "styal/arm-lab-bench-code"
MODEL = "styal/pointing-halo-multiturn-1e-merged"

SCRIPT = r'''set -e
uv pip install --system mujoco==4.1.0 >/dev/null 2>&1
apt-get update -qq >/dev/null 2>&1 || true
apt-get install -y -qq libosmesa6 >/dev/null 2>&1 || true
mkdir -p /tmp/arm-lab /results
cp -r /code/* /tmp/arm-lab/
cd /tmp/arm-lab
export MUJOCO_GL=osmesa
ARM_LAB_LOCK=/tmp/arm_lab_8092.pid python tools/calib_lab.py --port 8092 --seed 2 > /tmp/lab.log 2>&1 &
for i in $(seq 1 300); do
  if curl -sS --max-time 1 http://127.0.0.1:8092/state >/dev/null 2>&1; then break; fi
  sleep 1
done
python tools/multiturn_pick.py --lab http://127.0.0.1:8092 --seeds 2,3,4,8 --turns 3 \
  --model ''' + MODEL + r''' --device cuda --out /results/multiturn-pick
python - <<'PY2'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('styal/arm-lab-bench-code', repo_type='dataset', private=True, exist_ok=True)
api.upload_folder(repo_id='styal/arm-lab-bench-code', repo_type='dataset',
                  folder_path='/results', path_in_repo='multiturn-pick',
                  commit_message='Three-turn pick: the model retries from the last attempt')
print('uploaded multiturn pick', flush=True)
PY2
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        flavor="a10g-small",
        timeout="1h",
        name="halo-multiturn-pick",
        env={"HF_HOME": "/tmp/hf", "MUJOCO_GL": "osmesa",
             "TRANSFORMERS_VERBOSITY": "error",
             "HF_HUB_DISABLE_PROGRESS_BARS": "1",
             "TOKENIZERS_PARALLELISM": "false"},
        secrets={"HF_TOKEN": token},
        volumes=[
            Volume(type="dataset", source=CODE, mount_path="/code", read_only=True),
        ],
    )
    print("submitted", job.id, job.flavor, flush=True)


if __name__ == "__main__":
    main()
