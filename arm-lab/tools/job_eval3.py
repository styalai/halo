"""Run the reproduce command properly: three slices per model, on a cheap GPU.

    ./.venv/bin/python tools/job_eval3.py
"""

from __future__ import annotations

import os

from huggingface_hub import Volume, get_token, run_job

BASE = "mistralai/Ministral-3-3B-Reasoning-2512"
OURS = "styal/pointing-halo-multiturn-1e-merged"

SCRIPT = r'''set -e
mkdir -p /tmp/eval /out
cp -r /workspace/competition /tmp/eval/
cd /tmp/eval
python competition/eval.py --base mistralai/Ministral-3-3B-Reasoning-2512 \
    --model styal/pointing-halo-multiturn-1e-merged \
    --limit 20 --slices 3 --device cuda --out /out/eval-three.json
cat /out/eval-three.json
python - <<'PY2'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('styal/pointing-eval', repo_type='dataset', private=True, exist_ok=True)
api.upload_folder(repo_id='styal/pointing-eval', repo_type='dataset', folder_path='/out',
                  commit_message='Three-slice eval of the base model and the submitted model')
print('uploaded eval', flush=True)
PY2
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        flavor="a10g-small",
        timeout="2h",
        name="halo-eval-three",
        env={"HF_HOME": "/tmp/hf", "TRANSFORMERS_VERBOSITY": "error",
             "HF_HUB_DISABLE_PROGRESS_BARS": "1",
             "TOKENIZERS_PARALLELISM": "false"},
        secrets={"HF_TOKEN": token},
        volumes=[
            Volume(type="bucket", source="styal/jobs-artifacts", mount_path="/workspace",
                   path="halo-private-c452fbec", read_only=True),
        ],
    )
    print("submitted", job.id, job.flavor, flush=True)


if __name__ == "__main__":
    main()
