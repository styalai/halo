"""Submit GPU-only multi-turn SFT and evaluation after the CPU dataset job finishes.

    ./.venv/bin/python tools/job_multiturn_train.py
"""

from __future__ import annotations

import os

from huggingface_hub import Volume, get_token, run_job

SCRIPT = r'''set -e
mkdir -p /tmp/arm-lab /results
cp -r /workspace/arm-lab/vla /workspace/arm-lab/tools /tmp/arm-lab/
cd /tmp/arm-lab
hf download styal/pointing-halo-contract-thinking-merged --local-dir /tmp/merged
halo launch sft /workspace/arm-lab/configs/halo-sft-multiturn.yaml -- --max_steps=350 --report_to=none
python - <<'PY2'
from huggingface_hub import HfApi
api=HfApi()
for name,checkpoint in [('1e','checkpoint-175'),('2e','checkpoint-350')]:
    repo=f'styal/pointing-halo-multiturn-{name}'
    api.create_repo(repo,repo_type='model',private=True,exist_ok=True)
    api.upload_folder(repo_id=repo,repo_type='model',folder_path=f'/outputs/sft-multiturn/{checkpoint}',commit_message=f'Multi-turn SFT {name}')
    print('uploaded',repo,flush=True)
PY2
python /workspace/scripts/after_training/merge_peft_adapters.py --adapter_dir /outputs/sft-multiturn/checkpoint-175 --output_dir /tmp/multiturn-1e
python /workspace/scripts/after_training/merge_peft_adapters.py --adapter_dir /outputs/sft-multiturn/checkpoint-350 --output_dir /tmp/multiturn-2e
python tools/eval_multiturn.py --data /data --model /tmp/merged --limit 40 --batch 4 --out /results/multiturn-base
python tools/eval_multiturn.py --data /data --model /tmp/multiturn-1e --limit 40 --batch 4 --out /results/multiturn-1e
python tools/eval_multiturn.py --data /data --model /tmp/multiturn-2e --limit 40 --batch 4 --out /results/multiturn-2e
python tools/replay_multiturn.py --data /data --model /tmp/merged --limit 12 --out /results/replay-base
python tools/replay_multiturn.py --data /data --model /tmp/multiturn-1e --limit 12 --out /results/replay-1e
python tools/replay_multiturn.py --data /data --model /tmp/multiturn-2e --limit 12 --out /results/replay-2e
python tools/eval_offline.py --data /replay --model /tmp/merged --limit 100 --batch 8 --out /results/single-base
python tools/eval_offline.py --data /replay --model /tmp/multiturn-1e --limit 100 --batch 8 --out /results/single-1e
python tools/eval_offline.py --data /replay --model /tmp/multiturn-2e --limit 100 --batch 8 --out /results/single-2e
python - <<'PY2'
from huggingface_hub import HfApi
api=HfApi()
api.create_repo('styal/pointing-multiturn-results',repo_type='dataset',private=True,exist_ok=True)
api.upload_folder(repo_id='styal/pointing-multiturn-results',repo_type='dataset',folder_path='/results',commit_message='Base, one-epoch and two-epoch multi-turn, replay and single-action eval')
print('uploaded all eval results',flush=True)
PY2
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        flavor="rtx-pro-6000",
        timeout="4h",
        name="halo-multiturn-train-gpu",
        env={
            "HF_HOME": "/tmp/hf",
            "TRANSFORMERS_VERBOSITY": "error",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        },
        secrets={"HF_TOKEN": token},
        volumes=[
            Volume(type="bucket", source="styal/jobs-artifacts", mount_path="/workspace",
                   path="halo-private-c452fbec", read_only=True),
            Volume(type="dataset", source="styal/pointing-contract-multiturn",
                   mount_path="/data", read_only=True),
            Volume(type="dataset", source="styal/pointing-contract-thinking",
                   mount_path="/replay", read_only=True),
        ],
    )
    print("submitted", job.id, job.flavor, flush=True)


if __name__ == "__main__":
    main()
