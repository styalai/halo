"""GPU-only multi-turn SFT and evaluation.

    ./.venv/bin/python tools/job_multiturn_train.py

Order matters: train, merge both checkpoints, upload the weights, and only then run the
evaluations. The first attempt trained for 13 minutes and lost both checkpoints because
Halo's model card names a local path as `base_model` and the Hub refuses it at upload.
"""

from __future__ import annotations

import os

from huggingface_hub import Volume, get_token, run_job

BASE = "styal/pointing-halo-contract-thinking-merged"

SCRIPT = r'''set -e
mkdir -p /tmp/arm-lab /results
cp -r /workspace/arm-lab/vla /workspace/arm-lab/tools /tmp/arm-lab/
cd /tmp/arm-lab
hf download styal/pointing-halo-contract-thinking-merged --local-dir /tmp/merged
halo launch sft /workspace/arm-lab/configs/halo-sft-multiturn.yaml -- --max_steps=350 --report_to=none
echo "--- merging ---"
python /workspace/scripts/after_training/merge_peft_adapters.py --adapter_dir /outputs/sft-multiturn/checkpoint-175 --output_dir /tmp/multiturn-1e
python /workspace/scripts/after_training/merge_peft_adapters.py --adapter_dir /outputs/sft-multiturn/checkpoint-350 --output_dir /tmp/multiturn-2e
echo "--- uploading weights before any eval ---"
python - <<'PY2'
from huggingface_hub import HfApi
from tools.hf_upload import upload_model_folder
api = HfApi()
base = 'styal/pointing-halo-contract-thinking-merged'
for name, folder in (('1e', '/outputs/sft-multiturn/checkpoint-175'),
                     ('2e', '/outputs/sft-multiturn/checkpoint-350')):
    files = upload_model_folder(
        api, f'styal/pointing-halo-multiturn-{name}', folder, base=base,
        title=f'Multi-turn adapter ({name})',
        description='LoRA adapter trained on multi-goal episodes with continuation, '
                    'failure recovery and an explicit done action.',
        private=True)
    print('uploaded adapter', name, len(files), 'files', flush=True)
for name, folder in (('1e', '/tmp/multiturn-1e'), ('2e', '/tmp/multiturn-2e')):
    files = upload_model_folder(
        api, f'styal/pointing-halo-multiturn-{name}-merged', folder, base=base,
        title=f'Multi-turn merged model ({name})',
        description='The multi-turn adapter merged into the thinking-contract model, '
                    'ready to load with AutoModelForImageTextToText.',
        private=True, library='transformers')
    print('uploaded merged', name, len(files), 'files', flush=True)
PY2
echo "--- multiturn eval ---"
python tools/eval_multiturn.py --data /data --model /tmp/merged --limit 40 --batch 4 --out /results/multiturn-base
python tools/eval_multiturn.py --data /data --model /tmp/multiturn-1e --limit 40 --batch 4 --out /results/multiturn-1e
python tools/eval_multiturn.py --data /data --model /tmp/multiturn-2e --limit 40 --batch 4 --out /results/multiturn-2e
echo "--- replay eval ---"
python tools/replay_multiturn.py --data /data --model /tmp/merged --limit 12 --out /results/replay-base
python tools/replay_multiturn.py --data /data --model /tmp/multiturn-1e --limit 12 --out /results/replay-1e
python tools/replay_multiturn.py --data /data --model /tmp/multiturn-2e --limit 12 --out /results/replay-2e
echo "--- single-action eval ---"
python tools/eval_offline.py --data /replay --model /tmp/merged --limit 100 --batch 8 --out /results/single-base
python tools/eval_offline.py --data /replay --model /tmp/multiturn-1e --limit 100 --batch 8 --out /results/single-1e
python tools/eval_offline.py --data /replay --model /tmp/multiturn-2e --limit 100 --batch 8 --out /results/single-2e
python - <<'PY2'
from huggingface_hub import HfApi
api = HfApi()
api.create_repo('styal/pointing-multiturn-results', repo_type='dataset', private=True, exist_ok=True)
api.upload_folder(repo_id='styal/pointing-multiturn-results', repo_type='dataset',
                  folder_path='/results',
                  commit_message='Base, one-epoch and two-epoch multiturn, replay and single-action eval')
print('uploaded all eval results', flush=True)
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
        env={"HF_HOME": "/tmp/hf", "TRANSFORMERS_VERBOSITY": "error",
             "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
             "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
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
