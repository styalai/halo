"""Smoke the multi-turn GPU path before the real run.

Trains 8 steps on a 32-row subset, merges the adapter, and runs two episodes of each
evaluation. It proves Halo accepts the multi-image multi-turn rows, that every assistant
turn is supervised, that merging works, and that the eval imports without MuJoCo.

    ./.venv/bin/python tools/job_multiturn_smoke.py
"""

from __future__ import annotations

import os

from huggingface_hub import Volume, get_token, run_job

SCRIPT = r'''set -e
mkdir -p /tmp/arm-lab /results
cp -r /workspace/arm-lab/vla /workspace/arm-lab/tools /tmp/arm-lab/
cd /tmp/arm-lab
hf download styal/pointing-halo-contract-thinking-merged --local-dir /tmp/merged
halo launch sft /workspace/arm-lab/configs/halo-sft-multiturn.yaml -- --max_steps=8 --save_steps=8 --save_total_limit=1 --report_to=none
echo "--- checkpoint ---"
ls /outputs/sft-multiturn/checkpoint-8
python /workspace/scripts/after_training/merge_peft_adapters.py --adapter_dir /outputs/sft-multiturn/checkpoint-8 --output_dir /tmp/smoke-merged
ls /tmp/smoke-merged | head
echo "--- multiturn eval ---"
python tools/eval_multiturn.py --data /eval --model /tmp/smoke-merged --limit 2 --batch 1 --out /results/smoke-multiturn
echo "--- replay eval ---"
python tools/replay_multiturn.py --data /eval --model /tmp/smoke-merged --limit 2 --max-attempts 1 --out /results/smoke-replay
python - <<'PY2'
from huggingface_hub import HfApi
api=HfApi()
api.create_repo('styal/pointing-multiturn-smoke',repo_type='dataset',private=True,exist_ok=True)
api.upload_folder(repo_id='styal/pointing-multiturn-smoke',repo_type='dataset',folder_path='/results',commit_message='Multi-turn smoke: 8 training steps plus two evaluation episodes')
print('uploaded smoke results',flush=True)
PY2
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        # 22 GB is not enough for a 4,096-token multi-image batch: the first smoke run
        # reached training step 0 and raised CUDA OOM. The real run uses the same flavor.
        flavor="rtx-pro-6000",
        timeout="90m",
        name="halo-multiturn-smoke",
        env={"HF_HOME": "/tmp/hf", "TRANSFORMERS_VERBOSITY": "error",
             "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
             "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        secrets={"HF_TOKEN": token},
        volumes=[
            Volume(type="bucket", source="styal/jobs-artifacts", mount_path="/workspace",
                   path="halo-private-c452fbec", read_only=True),
            Volume(type="dataset", source="styal/pointing-contract-multiturn-smoke",
                   mount_path="/data", read_only=True),
            Volume(type="dataset", source="styal/pointing-contract-multiturn",
                   mount_path="/eval", read_only=True),
        ],
    )
    print("submitted", job.id, job.flavor, flush=True)


if __name__ == "__main__":
    main()
