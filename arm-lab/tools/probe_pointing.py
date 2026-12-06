"""Image-only pointing probe: ask for a point and compare it with the simulator label.

No arm state, no red cross, no grid. This measures the model's raw visual grounding and
reports signed mean dx and dy, mean absolute error and per-shape results.

    ./.venv/bin/python tools/probe_pointing.py --samples 20
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from tools.make_pointing_dataset import POINT_SYSTEM
from tools.answer_formats import parse
from vla.policy import VlmPolicy

ROWS = Path(__file__).resolve().parents[1] / "data" / "pointing-sample" / "rows.jsonl"
OUT = Path(__file__).resolve().parents[1] / "data" / "pointing-probe.json"


def parse_point(text: str):
    point = parse(text)
    return None if point is None else np.asarray(point, dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--model", default="mistralai/Ministral-3-3B-Reasoning-2512")
    parser.add_argument("--rows", default=str(ROWS))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines()]
    by_shape = defaultdict(list)
    for row in rows:
        by_shape[row["shape"]].append(row)
    chosen = []
    per_shape = max(1, args.samples // max(1, len(by_shape)))
    for shape in sorted(by_shape):
        chosen.extend(by_shape[shape][:per_shape])
    chosen = chosen[: args.samples]
    policy = VlmPolicy(args.model, max_new_tokens=128, dtype="bfloat16")
    processor = getattr(policy.processor, "image_processor", None)
    if processor is not None and hasattr(processor, "size"):
        processor.size = {"longest_edge": 640}
    results = []
    for row in chosen:
        image = Image.open(Path(args.rows).parent / row["image"]).convert("RGB")
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": POINT_SYSTEM}]},
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": "Task: " + row["instruction"]},
            ]},
        ]
        answer = policy([image], conversation)
        point = parse_point(answer)
        if point is None:
            print(f"{row['instruction']:42} invalid", flush=True)
            results.append({**row, "prediction": None, "answer": answer})
            continue
        exact = np.asarray(row["point_exact"], dtype=float)
        dx, dy = float(point[0] - exact[0]), float(point[1] - exact[1])
        print(f"{row['instruction']:42} true [{exact[0]:.0f}, {exact[1]:.0f}] "
              f"pred [{point[0]:.0f}, {point[1]:.0f}]  dx {dx:+.1f} dy {dy:+.1f}",
              flush=True)
        results.append({**row, "prediction": [float(point[0]), float(point[1])],
                        "dx": dx, "dy": dy, "answer": answer})
    valid = [row for row in results if row.get("prediction") is not None]
    if valid:
        dx = np.array([row["dx"] for row in valid])
        dy = np.array([row["dy"] for row in valid])
        print(f"\nvalid {len(valid)} / {len(results)}")
        print(f"mean dx {dx.mean():+.2f} px, mean dy {dy.mean():+.2f} px")
        print(f"mean |dx| {np.abs(dx).mean():.2f} px, mean |dy| {np.abs(dy).mean():.2f} px")
        print(f"median dx {np.median(dx):+.2f} px, median dy {np.median(dy):+.2f} px")
        for shape in sorted(by_shape):
            part = [row for row in valid if row["shape"] == shape]
            if part:
                sx = np.mean([row["dx"] for row in part])
                sy = np.mean([row["dy"] for row in part])
                print(f"  {shape:8} n={len(part):2d}  dx {sx:+.1f}  dy {sy:+.1f}")
    Path(args.out).write_text(json.dumps(results, indent=1) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
