"""Score two pointing adapters on the same held-out rows, split by image kind.

The trainer reports one global mean over 24 rows, which hides the rows that use a
320 crop: they are much easier, and a change that helps them can hide a regression on
full frames, which is all the website ever sends.

This script asks every adapter the same site prompt on the same rows and prints the
mean, median and p90 for full rows and crop rows separately.

    ./.venv/bin/python tools/probe_adapters.py \
        --adapter styal/visual-pointing-lora-crop styal/visual-pointing-lora-mix
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from tools.answer_formats import format_for, parse, system_prompt
from vla.policy import VlmPolicy

ROOT = Path(__file__).resolve().parents[1] / "data" / "visual-pointing-mix"
OUT = Path(__file__).resolve().parents[1] / "data" / "adapter-probe.json"
SIZE = 640
SITE_SYSTEM = system_prompt(format_for(0), 0)


def load_rows(root: Path, limit: int) -> list[dict]:
    rows = [json.loads(line) for line in
            (root / "validation.jsonl").read_text().splitlines()]
    return [row for row in rows if row.get("point") is not None][:limit]


def conversation(system: str, instruction: str) -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Task: " + instruction},
        ]},
    ]


def ask(policy, row: dict, root: Path) -> dict:
    image = Image.open(root / row["image"]).convert("RGB")
    if image.size != (SIZE, SIZE):
        image = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    answer = policy([image], conversation(SITE_SYSTEM, row["instruction"]))
    point = parse(answer, "point")
    result = {"instruction": row["instruction"], "answer": answer.strip()[:120],
              "feature": row.get("feature"), "crop": bool(row.get("crop_size")),
              "point": None, "exact": None}
    if point is None:
        return result
    target = np.asarray(row["point"], dtype=float)
    if row.get("crop_size"):
        scale = float(row["crop_size"]) / SIZE
        origin = np.asarray(row["crop_origin"], dtype=float)
        predicted = origin + np.asarray(point) * scale
        truth = np.asarray(row["point_global"], dtype=float)
    else:
        predicted = np.asarray(point, dtype=float)
        truth = target
    result["point"] = [int(round(value)) for value in point]
    result["distance"] = round(float(np.linalg.norm(predicted - truth)), 2)
    result["dx"] = round(float(predicted[0] - truth[0]), 2)
    result["dy"] = round(float(predicted[1] - truth[1]), 2)
    return result


def summarise(results: list[dict]) -> dict:
    rows = [item for item in results if item.get("distance") is not None]
    if not rows:
        return {"n": 0}
    values = np.asarray([item["distance"] for item in rows], dtype=float)
    dx = np.asarray([item["dx"] for item in rows], dtype=float)
    dy = np.asarray([item["dy"] for item in rows], dtype=float)
    return {"n": int(values.size),
            "mean": round(float(values.mean()), 2),
            "median": round(float(np.median(values)), 2),
            "p90": round(float(np.percentile(values, 90)), 2),
            "dx": round(float(dx.mean()), 2), "dy": round(float(dy.mean()), 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", nargs="+",
                        default=["styal/visual-pointing-lora-crop",
                                 "styal/visual-pointing-lora-mix"])
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--device", default=None,
                        help="cuda, mps or cpu; by default cuda when it is available")
    parser.add_argument("--rows", default=str(ROOT))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    root = Path(args.rows)
    shared = load_rows(root, args.limit)
    device = args.device
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "mps"
    print(f"{len(shared)} rows on {device} from {root}", flush=True)

    report = {"rows": len(shared), "adapters": {}}
    for name in args.adapter:
        print(f"\nloading {name} ...", flush=True)
        policy = VlmPolicy(name, device=device, max_new_tokens=args.max_new_tokens)
        results = []
        for index, row in enumerate(shared):
            item = ask(policy, row, root)
            results.append(item)
            kind = "crop " if item["crop"] else "full "
            got = item.get("point") or "no point"
            print(f"  {index:2d} {kind} {item['instruction'][:52]:52} "
                  f"-> {got} ({item.get('distance')})", flush=True)
        full = summarise([item for item in results if not item["crop"]])
        crop = summarise([item for item in results if item["crop"]])
        every = summarise(results)
        report["adapters"][name] = {"full": full, "crop": crop, "all": every,
                                    "results": results}
        print(f"{name}\n  full {full}\n  crop {crop}\n  all  {every}", flush=True)
        del policy
        try:
            import gc

            import torch

            gc.collect()
            torch.mps.empty_cache()
        except Exception:
            pass

    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {args.out}")
    print(f"{'adapter':44} {'full':>7} {'crop':>7} {'all':>7}")
    for name, data in report["adapters"].items():
        print(f"{name:44} {data['full'].get('mean', 0):7.2f} "
              f"{data['crop'].get('mean', 0):7.2f} {data['all'].get('mean', 0):7.2f}")


if __name__ == "__main__":
    main()
