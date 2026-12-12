"""Score both models on the card the manifest names, and time the command.

The three-slice eval first ran on an a10g-small, which `run.hardware` cannot name: the
field takes H100, H200, B200, B300 or RTX 6000 PRO. This runs the identical command on an
RTX 6000 PRO, times it, and uploads the result next to the first one.

    ./.venv/bin/python tools/job_eval3_rtx.py
"""

from __future__ import annotations

import os

from huggingface_hub import Volume, get_token, run_job

BASE = "mistralai/Ministral-3-3B-Reasoning-2512"
OURS = "styal/Armstral-3B"

SCRIPT = r'''set -e
mkdir -p /tmp/eval /out
cp -r /workspace/competition /tmp/eval/
cd /tmp/eval
start=$(date +%s)
python competition/eval.py --base mistralai/Ministral-3-3B-Reasoning-2512 \
    --model styal/Armstral-3B \
    --limit 20 --slices 3 --device cuda --out /out/eval-three-rtx.json
end=$(date +%s)
echo "elapsed_seconds=$((end - start))" | tee /out/elapsed.txt
python - <<'PY2'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('styal/pointing-eval', repo_type='dataset', private=True, exist_ok=True)
for name in ('eval-three-rtx.json', 'elapsed.txt'):
    api.upload_file(path_or_fileobj=f'/out/{name}', path_in_repo=name,
                    repo_id='styal/pointing-eval', repo_type='dataset',
                    commit_message='Three-slice eval on RTX 6000 PRO, with the wall time of the command')
print('uploaded eval on rtx', flush=True)
PY2
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        flavor="rtx-pro-6000",
        timeout="2h",
        name="halo-eval-three-rtx",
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
