"""Submit a Halo SFT run to HuggingFace Jobs.

    ./.venv/bin/python tools/submit_job.py --dry-run            # print the command, submit nothing
    ./.venv/bin/python tools/submit_job.py                      # the smoke run
    ./.venv/bin/python tools/submit_job.py --steps 0 --name so101-sft --timeout 2h \
        --hub-model-id styal/so101-ministral-lora                # the real run

The config and the rows travel in a private dataset repo, because a job runs the Halo
copy inside the image and cannot see this checkout. The job installs trackio, fetches
its config, and launches.

Needs a token with `job.write` — a fine-grained token without it fails with
`403 ... missing permissions: job.write`.
"""

from __future__ import annotations

import argparse
import os
import sys

IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"   # the Blackwell image, for rtx-pro-6000
DATASET = "styal/so101-halo-sft"   # where the config and, for the action runs, the rows live


def build(args) -> list[str]:
    steps = [f"--output_dir={args.output_dir}", f"--run_name={args.name}"]
    if args.steps:
        steps += [f"--max_steps={args.steps}"]
    if args.hub_model_id:
        steps += ["--push_to_hub=true", f"--hub_model_id={args.hub_model_id}"]
    inner = " ".join(steps)
    return [
        "bash", "-lc",
        "set -e; "
        "uv pip install --system trackio; "
        f"hf download {args.dataset} {args.config} --repo-type dataset --local-dir /tmp/cfg; "
        f"halo launch sft /tmp/cfg/{args.config} -- {inner}",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DATASET, help="repo holding the config and the rows")
    parser.add_argument("--config", default="so101-smoke.yaml", help="config file in the dataset repo")
    parser.add_argument("--name", default="so101-smoke")
    parser.add_argument("--steps", type=int, default=20, help="0 trains epochs instead")
    parser.add_argument("--flavor", default="rtx-pro-6000")
    parser.add_argument("--timeout", default="40m")
    parser.add_argument("--output-dir", default="/outputs/so101-run",
                        help="under the mounted bucket, so the run survives the container")
    parser.add_argument("--bucket", default="styal/halo-runs")
    parser.add_argument("--hub-model-id", default="")
    parser.add_argument("--trackio-space", default="styal/so101-trackio",
                        help="a Gradio Trackio space; a static one cannot accept logs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    command = build(args)
    print("image:  ", IMAGE)
    print("flavor: ", args.flavor, "| timeout", args.timeout)
    print("trackio:", args.trackio_space)
    print("command:", command[-1])
    if args.dry_run:
        return

    from huggingface_hub import Volume, get_token, run_job

    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise SystemExit("run `hf auth login` or export HF_TOKEN")
    job = run_job(
        image=IMAGE,
        command=command,
        flavor=args.flavor,
        timeout=args.timeout,
        name=args.name,
        env={
            "HF_HOME": "/tmp/hf",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TRACKIO_SPACE_ID": args.trackio_space,
            # transformers logs an INFO line per image about a `size` it only uses to count
            # placeholders; the resize itself is correct, the line is pure noise.
            "TRANSFORMERS_VERBOSITY": "error",
            "TRACKIO_PROJECT": "wc-so101",
        },
        secrets={"HF_TOKEN": token},
        volumes=[Volume(type="bucket", source=args.bucket, mount_path="/outputs")],
    )
    print(f"submitted: {job.id}\n{job.url}")


if __name__ == "__main__":
    sys.exit(main())
