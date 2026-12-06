# /// script
# dependencies = [
#   "torch",
#   "torchvision",
#   "transformers>=5.0",
#   "peft>=0.15",
#   "accelerate",
#   "pillow",
#   "huggingface_hub",
# ]
# ///
"""Score every system prompt and answer shape on the same held-out full frames.

The trainer measures each row with the prompt that row carries, so its average hides
how much the answer shape costs. The website sends one fixed prompt, so this sweep asks
every prompt to the same adapters on the same full frames and prints a shape by voice
table of pixel error.

    ./.venv/bin/python tools/probe_prompts.py --adapter styal/visual-pointing-lora-mix
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from tools.answer_formats import FORMATS, answer, format_for, parse, system_prompt
from vla.policy import VlmPolicy

ROOT = Path(__file__).resolve().parents[1] / "data" / "visual-pointing-mix"
OUT = Path(__file__).resolve().parents[1] / "data" / "prompt-probe.json"
SIZE = 640


def load_rows(root: Path, limit: int) -> list[dict]:
    rows = [json.loads(line) for line in
            (root / "validation.jsonl").read_text().splitlines()]
    full = [row for row in rows if row.get("point") is not None and not row.get("crop_size")]
    return full[:limit]


def conversation(system: str, instruction: str) -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Task: " + instruction},
        ]},
    ]


def prompt_grid() -> list[dict]:
    grid = []
    for index, fmt in enumerate(FORMATS):
        for variant in range(3):
            grid.append({"format": format_for(index), "variant": variant,
                         "system": system_prompt(format_for(index), variant)})
    return grid


def score(policy, rows: list[dict], root: Path, system: str, key: str) -> dict:
    errors, misses = [], 0
    for row in rows:
        image = Image.open(root / row["image"]).convert("RGB")
        if image.size != (SIZE, SIZE):
            image = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        text = policy([image], conversation(system, row["instruction"]))
        point = parse(text, key)
        if point is None:
            misses += 1
            continue
        truth = np.asarray(row["point"], dtype=float)
        errors.append(float(np.linalg.norm(np.asarray(point, dtype=float) - truth)))
    if not errors:
        return {"n": 0, "misses": misses}
    values = np.asarray(errors)
    return {"n": int(values.size), "misses": misses,
            "mean": round(float(values.mean()), 2),
            "median": round(float(np.median(values)), 2),
            "p90": round(float(np.percentile(values, 90)), 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", nargs="+",
                        default=["styal/visual-pointing-lora-mix",
                                 "styal/visual-pointing-lora-crop"])
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--device", default=None,
                        help="cuda, mps or cpu; by default cuda when it is available")
    parser.add_argument("--rows", default=str(ROOT))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    root = Path(args.rows)
    rows = load_rows(root, args.limit)
    grid = prompt_grid()
    device = args.device
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "mps"
    print(f"{len(rows)} full rows, {len(grid)} prompts on {device} from {root}", flush=True)

    report = {"rows": len(rows), "adapters": {}}
    for name in args.adapter:
        print(f"\nloading {name} ...", flush=True)
        policy = VlmPolicy(name, device=device, max_new_tokens=args.max_new_tokens)
        table = {}
        for index, item in enumerate(grid):
            key = item["format"]["answer_key"]
            result = score(policy, rows, root, item["system"], key)
            table[f"{key}/{item['variant']}"] = result
            print(f"  {key:7} voice {item['variant']}  mean {result.get('mean')} "
                  f"median {result.get('median')} p90 {result.get('p90')} "
                  f"misses {result.get('misses')}", flush=True)
        best = min((entry for entry in table.items() if entry[1].get("mean") is not None),
                   key=lambda pair: pair[1]["mean"])
        report["adapters"][name] = {"table": table, "best": best[0]}
        print(f"{name} best {best[0]} mean {best[1]['mean']}", flush=True)
        del policy
        try:
            import gc

            import torch

            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass

    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {args.out}")
    for name, data in report["adapters"].items():
        print(f"\n{name}")
        keys = [item["format"]["answer_key"] for item in FORMATS]
        print(f"  {'shape':8} {'voice 0':>9} {'voice 1':>9} {'voice 2':>9}")
        for key in keys:
            cells = []
            for variant in range(3):
                entry = data["table"].get(f"{key}/{variant}", {})
                cells.append(entry.get("mean"))
            print(f"  {key:8} " + " ".join(f"{value:9.2f}" if value is not None
                                            else f"{'-':>9}" for value in cells))


if __name__ == "__main__":
    main()
