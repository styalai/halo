"""Run the manifest's reproduce command on a cheap GPU and time it.

    ./.venv/bin/python tools/job_reproduce.py
"""

from __future__ import annotations

import os

from huggingface_hub import Volume, get_token, run_job

CODE = "styal/arm-lab-bench-code"

SCRIPT = r'''set -e
mkdir -p /tmp/eval /results
cp /code/reproduce/eval.py /tmp/eval/eval.py
cd /tmp/eval
start=$(date +%s)
python eval.py --base mistralai/Ministral-3-3B-Reasoning-2512 \
    --model styal/Armstral-3B --limit 20 --slices 3 --device cuda \
    --out /results/eval-reproduce.json
end=$(date +%s)
echo "elapsed_seconds=$((end - start))" | tee /results/elapsed.txt
python - <<'PY2'
from huggingface_hub import HfApi
api = HfApi()
for name in ('eval-reproduce.json', 'elapsed.txt'):
    api.upload_file(path_or_fileobj=f'/results/{name}', path_in_repo=f'reproduce/{name}',
                    repo_id='styal/arm-lab-bench-code', repo_type='dataset',
                    commit_message='Reproduce command: base and submission')
print('uploaded reproduce', flush=True)
PY2
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        flavor="a10g-small",
        timeout="1h",
        name="halo-reproduce-eval",
        env={"HF_HOME": "/tmp/hf", "TRANSFORMERS_VERBOSITY": "error",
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
