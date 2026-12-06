"""Test crop-and-zoom refinement for the pointing adapter.

Stage 1 points on the full 640 image. Stage 2 crops a square around that point (or around
the true point, as an oracle upper bound), resizes it to 640, asks again, and maps the
local point back to the full image.

    ./.venv/bin/python tools/probe_crop.py --rows 16 --sizes 240 320
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from tools.make_pointing_dataset import POINT_SYSTEM
from tools.probe_pointing import parse_point
from vla.policy import VlmPolicy

ROOT = Path(__file__).resolve().parents[1] / "data" / "visual-pointing"


def crop_system(size: int, x0: int, y0: int) -> str:
    return f"""You are the pointing module of a robot arm. This image is a {size} by {size}
crop from a 640 by 640 picture. The crop starts at original pixel ({x0}, {y0}) and has
been enlarged to 640 by 640.

Locate the requested object part in this crop. Answer with exactly one JSON object:

{{"point": [u, v]}}

u and v are integer pixels in this 640 by 640 crop, from 0 to 639. No other text."""


def ask(policy, image, system: str, instruction: str):
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Task: " + instruction},
        ]},
    ]
    return parse_point(policy([image], conversation))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=16)
    parser.add_argument("--sizes", nargs="+", type=int, default=[240, 320])
    parser.add_argument("--adapter", default="styal/visual-pointing-lora")
    parser.add_argument("--out", default="data/crop-probe.json")
    args = parser.parse_args()
    rows = [json.loads(line) for line in (ROOT / "validation.jsonl").read_text().splitlines()]
    rows = rows[: args.rows]
    policy = VlmPolicy(args.adapter, max_new_tokens=64, dtype="bfloat16")
    policy.processor.image_processor.size = {"longest_edge": 640}
    results = []
    for row in rows:
        image = Image.open(ROOT / row["image"]).convert("RGB")
        target = np.asarray(row["point"], dtype=float)
        full = ask(policy, image, row.get("system", POINT_SYSTEM), row["instruction"])
        if full is None:
            print(f"{row['instruction'][:35]:35} full invalid")
            continue
        full_error = float(np.linalg.norm(full - target))
        print(f"{row['instruction'][:35]:35} full {full_error:6.1f} px", flush=True)
        record = {"row": row, "full": [float(x) for x in full], "full_error": full_error,
                  "crops": []}
        for size in args.sizes:
            for centre_name, centre in (("oracle", target), ("predicted", full)):
                x0 = int(np.clip(round(centre[0] - size / 2), 0, 640 - size))
                y0 = int(np.clip(round(centre[1] - size / 2), 0, 640 - size))
                crop = image.crop((x0, y0, x0 + size, y0 + size)).resize(
                    (640, 640), Image.Resampling.LANCZOS)
                local = ask(policy, crop, crop_system(size, x0, y0), row["instruction"])
                if local is None:
                    error = None
                else:
                    global_point = np.array([x0 + local[0] * size / 640.0,
                                             y0 + local[1] * size / 640.0])
                    error = float(np.linalg.norm(global_point - target))
                record["crops"].append({"size": size, "centre": centre_name,
                                        "x0": x0, "y0": y0,
                                        "local": None if local is None else [float(x) for x in local],
                                        "error": error})
                print(f"  {size} {centre_name:9} "
                      f"{'invalid' if error is None else f'{error:6.1f} px'}", flush=True)
        results.append(record)
    print("\nSUMMARY")
    print(f"full n={len(results)} mean={np.mean([r['full_error'] for r in results]):.2f} px")
    for size in args.sizes:
        for centre_name in ("oracle", "predicted"):
            values = [c["error"] for r in results for c in r["crops"]
                      if c["size"] == size and c["centre"] == centre_name
                      and c["error"] is not None]
            print(f"{size} {centre_name:9} n={len(values)} mean={np.mean(values):.2f} px")
    Path(args.out).write_text(json.dumps(results, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
