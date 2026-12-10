"""Does forcing the image processor to 640 hurt, compared with the trained 1540?

The demo, the Space app and six tools set `longest_edge` to 640 while Halo trained with the
processor default of 1540. This scores the same model and the same episodes both ways.

    ./.venv/bin/python tools/job_resolution.py
"""

from __future__ import annotations

import os

from huggingface_hub import Volume, get_token, run_job

SCRIPT = r'''set -e
mkdir -p /tmp/arm-lab /results
cp -r /workspace/arm-lab/vla /workspace/arm-lab/tools /tmp/arm-lab/
cd /tmp/arm-lab
hf download styal/pointing-halo-multiturn-1e-merged --local-dir /tmp/one
echo "--- trained resolution (processor default 1540) ---"
python tools/eval_multiturn.py --data /data --model /tmp/one --limit 120 --batch 4 --out /results/res-1540
echo "--- forced 640, what the demo has been using ---"
python tools/eval_multiturn.py --data /data --model /tmp/one --limit 120 --batch 4 --image-size 640 --out /results/res-640
echo "--- forced 768 ---"
python tools/eval_multiturn.py --data /data --model /tmp/one --limit 120 --batch 4 --image-size 768 --out /results/res-768
python - <<'PY2'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('styal/pointing-resolution-check', repo_type='dataset', private=True, exist_ok=True)
api.upload_folder(repo_id='styal/pointing-resolution-check', repo_type='dataset',
                  folder_path='/results',
                  commit_message='Pointing at the trained resolution versus 640 and 768')
print('uploaded resolution results', flush=True)
PY2
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        flavor="rtx-pro-6000",
        timeout="3h",
        name="halo-resolution-check",
        env={"HF_HOME": "/tmp/hf", "TRANSFORMERS_VERBOSITY": "error",
             "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
             "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        secrets={"HF_TOKEN": token},
        volumes=[
            Volume(type="bucket", source="styal/jobs-artifacts", mount_path="/workspace",
                   path="halo-private-c452fbec", read_only=True),
            Volume(type="dataset", source="styal/pointing-contract-multiturn",
                   mount_path="/data", read_only=True),
        ],
    )
    print("submitted", job.id, job.flavor, flush=True)


if __name__ == "__main__":
    main()
