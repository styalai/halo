"""Bench the pick slice on a cheap GPU, with the code the checkout has now.

The pick bench is 16 rows (four seeds, four cubes). Run on the Mac it takes half an
hour; on an a10g-small with four labs it is a few minutes. The code is mounted from a
private dataset because the job image holds the checkout from an earlier snapshot, not
this one.

    ./.venv/bin/python tools/job_pick_bench.py
"""

from __future__ import annotations

import os

from huggingface_hub import Volume, get_token, run_job

CODE = "styal/arm-lab-bench-code"
MODEL = "styal/pointing-halo-multiturn-1e-merged"
LABS = ",".join(f"http://127.0.0.1:{port}" for port in (8092, 8093, 8094, 8095))

SCRIPT = r'''set -e
uv pip install --system mujoco==4.1.0 >/dev/null 2>&1
apt-get update -qq >/dev/null 2>&1 || true
apt-get install -y -qq libosmesa6 >/dev/null 2>&1 || true
mkdir -p /tmp/arm-lab /results
cp -r /code/* /tmp/arm-lab/
cd /tmp/arm-lab
export MUJOCO_GL=osmesa
for port in 8092 8093 8094 8095; do
  ARM_LAB_LOCK=/tmp/arm_lab_$port.pid python tools/calib_lab.py --port $port --seed 2 > /tmp/lab-$port.log 2>&1 &
done
ready=0
for i in $(seq 1 300); do
  ready=1
  for port in 8092 8093 8094 8095; do
    if ! curl -sS --max-time 1 http://127.0.0.1:$port/state >/dev/null 2>&1; then ready=0; fi
  done
  if [ "$ready" = "1" ]; then break; fi
  sleep 1
done
python tools/test_contract.py --kind pick --seeds 2,3,4,8 --trials 4 \
  --labs ''' + LABS + r''' \
  --adapter ''' + MODEL + r''' --device cuda --batch 16 --out /results/pick
python - <<'PY2'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('styal/arm-lab-bench-code', repo_type='dataset', private=True, exist_ok=True)
api.upload_folder(repo_id='styal/arm-lab-bench-code', repo_type='dataset',
                  folder_path='/results', path_in_repo='pick-bench',
                  commit_message='Pick slice: four seeds, four cubes, fine search')
print('uploaded pick bench', flush=True)
PY2
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        flavor="a10g-small",
        timeout="1h",
        name="halo-pick-bench",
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
