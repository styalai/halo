"""Run competition/reproduce.sh end to end on the card the manifest names.

    ./.venv/bin/python tools/job_reproduce_full.py
"""

from __future__ import annotations

import os

from huggingface_hub import Volume, get_token, run_job

CODE = "styal/arm-lab-bench-code"

SCRIPT = r'''set -e
mkdir -p /tmp/work /tmp/reproduce
cp -a /workspace/. /tmp/work/
# The checkout's halo and scripts, not the image's: the submitted config uses the
# vision_lr key that the branch adds to halo/.
rm -rf /tmp/work/halo /tmp/work/scripts
cp -a /code/repo/halo /code/repo/scripts /tmp/work/
mkdir -p /tmp/work/competition /tmp/work/arm-lab/configs
cp /code/submission/competition/reproduce.sh /tmp/work/competition/
cp /code/submission/competition/eval.py /tmp/work/competition/
cp /code/submission/arm-lab/configs/halo-sft-v3-exact.yaml /tmp/work/arm-lab/configs/
cp /code/submission/arm-lab/configs/halo-sft-contract-thinking.yaml /tmp/work/arm-lab/configs/
cp /code/submission/arm-lab/configs/halo-sft-multiturn.yaml /tmp/work/arm-lab/configs/
chmod +x /tmp/work/competition/reproduce.sh
cd /tmp/work
export RUN_ROOT=/tmp/reproduce
export FULL=1
export MOUNT_ROOT=/datasets
export BASE_DIR=/base
bash competition/reproduce.sh
python - <<'PY2'
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(folder_path='/tmp/reproduce', repo_id='styal/arm-lab-bench-code',
                  repo_type='dataset', path_in_repo='reproduce-full',
                  allow_patterns=['*.json', '*.log'],
                  commit_message='Full reproduce: three stages, merge, eval')
print('uploaded reproduce-full', flush=True)
PY2
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        flavor="rtx-pro-6000",
        timeout="4h",
        name="halo-reproduce-full",
        env={"HF_HOME": "/tmp/hf", "TRANSFORMERS_VERBOSITY": "error",
             "HF_HUB_DISABLE_PROGRESS_BARS": "1",
             "TOKENIZERS_PARALLELISM": "false"},
        secrets={"HF_TOKEN": token},
        volumes=[
            Volume(type="dataset", source=CODE, mount_path="/code", read_only=True),
            Volume(type="dataset", source="styal/pointing-merged",
                   mount_path="/datasets/pointing", read_only=True),
            Volume(type="dataset", source="styal/pointing-contract-thinking",
                   mount_path="/datasets/contract", read_only=True),
            Volume(type="dataset", source="styal/Armstral-3B-pointing-multiturn",
                   mount_path="/datasets/multiturn", read_only=True),
            Volume(type="model", source="mistralai/Ministral-3-3B-Reasoning-2512",
                   mount_path="/base", read_only=True),
        ],
    )
    print("submitted", job.id, job.flavor, flush=True)


if __name__ == "__main__":
    main()
