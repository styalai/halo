"""Fold a LoRA adapter into the base weights and save the result.

An adapter is 136 MB and needs the 7.7 GB release it was trained on, wrapped by PEFT on
every load. Merging writes one ordinary model directory: it loads with plain
`from_pretrained`, no peft dependency, and the numbers are identical — the adapter's
delta is added to the weights once instead of on every forward.

    ./.venv/bin/python tools/merge_adapter.py \
        --adapter styal/so101-ministral-lora \
        --out /Users/arthur/Documents/code/whitecircle/ministral-so101
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForImageTextToText, AutoProcessor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="styal/so101-ministral-lora")
    parser.add_argument("--out", default="/Users/arthur/Documents/code/whitecircle/ministral-so101")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="mps", help="merging in place on the GPU avoids a second copy")
    parser.add_argument("--local-base", default="/Users/arthur/Documents/code/whitecircle/ministral")
    args = parser.parse_args()

    config = json.loads(Path(hf_hub_download(args.adapter, "adapter_config.json")).read_text())
    base_id = config["base_model_name_or_path"]
    # prefer the copy already on disk: this is 7.7 GB and the Hub copy is the same bytes
    local = Path(args.local_base)
    if (local / "config.json").exists():
        print(f"using the local base at {local}")
        base_id = str(local)
    print(f"adapter {args.adapter} on {base_id} (r={config['r']}, {len(config['target_modules'])} module kinds)")

    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(base_id, fix_mistral_regex=True)
    model = AutoModelForImageTextToText.from_pretrained(
        base_id, dtype=getattr(torch, args.dtype)).to(args.device)
    print(f"base loaded in {time.perf_counter() - started:.0f} s")

    from peft import PeftModel

    merged = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    merged = merged.to("cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, safe_serialization=True)
    processor.save_pretrained(out)
    print(f"merged to {out} in {time.perf_counter() - started:.0f} s")
    print("  files:", len(list(out.iterdir())), "| size %.1f GB" % (
        sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9))


if __name__ == "__main__":
    main()
