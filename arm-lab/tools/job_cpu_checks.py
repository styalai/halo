"""Run the checks the house rules ask for on the Halo code this branch changes.

The branch adds two SFT options (`vision_lr`, `train_on_assistant_marker`) and touches the
collators, the optimiser groups and the parallelism arguments. `halo/` runs only in the
Halo image on Linux, so this job runs ruff, the convention tests and the CPU tests of what
was touched, in the 1.3.0 image the judges rerun in.

    ./.venv/bin/python tools/job_cpu_checks.py
"""

from __future__ import annotations

import os

from huggingface_hub import Volume, get_token, run_job

SCRIPT = r'''set -e
cd /workspace
echo "=== python / halo ==="
python -c "import sys, halo; print(sys.version.split()[0], '| halo', halo.__version__ if hasattr(halo,'__version__') else 'n/a', '|', halo.__file__)"
echo "=== ruff ==="
ruff check --no-cache halo/configs/sft.py halo/configs/parallelism_arguments.py \
    halo/data/collators halo/optimizers/param_groups.py halo/distributed/parallelism_config.py \
    tests/cpu/optimizers/test_vision_lr_groups.py tests/cpu/data/test_vlm_completion_probe.py
echo "=== conventions ==="
pytest -q -p no:cacheprovider -m cpu tests/cpu/conventions
echo "=== touched areas ==="
pytest -q -p no:cacheprovider -m cpu tests/cpu/config/test_args_field_pin.py tests/cpu/data tests/cpu/optimizers
echo "=== done ==="
'''


def main() -> None:
    token = os.environ.get("HF_TOKEN") or get_token()
    job = run_job(
        image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        command=["bash", "-c", SCRIPT],
        flavor="a10g-small",
        timeout="1h",
        name="halo-cpu-checks",
        env={"HF_HOME": "/tmp/hf", "RUFF_CACHE_DIR": "/tmp/ruff", "PYTHONDONTWRITEBYTECODE": "1", "TRANSFORMERS_VERBOSITY": "error",
             "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"},
        secrets={"HF_TOKEN": token},
        volumes=[
            Volume(type="bucket", source="styal/jobs-artifacts", mount_path="/workspace",
                   path="halo-private-c452fbec", read_only=True),
        ],
    )
    print("submitted", job.id, job.flavor, flush=True)


if __name__ == "__main__":
    main()
