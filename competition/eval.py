"""Score a model on the held-out pointing task, with nothing but transformers and PIL.

One command, no installs, no token, nothing uploaded. It reads the public validation
split, asks the model for one primitive per row, and prints action match and pixel error
in the source image's own coordinates.

    python competition/eval.py --model styal/pointing-halo-multiturn-1e-merged
    python competition/eval.py --base mistralai/Ministral-3-3B-Reasoning-2512
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from io import BytesIO
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ACTIONS = ("touch", "go", "pick", "place", "push", "jaw", "done")
SIZE = 640


def load_rows(repo: str, split: str) -> list[dict]:
    """Rows with their pictures inline, so a run needs no second download."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, f"halo/{split}.jsonl", repo_type="dataset")
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def payload(part: dict):
    """A picture from a data URI or a local path, as PIL."""
    from PIL import Image

    image = part.get("image") or ""
    if image.startswith("data:"):
        import base64

        return Image.open(BytesIO(base64.b64decode(image.split(",", 1)[1]))).convert("RGB")
    return Image.open(image).convert("RGB")


def parse_answer(text: str):
    """The last JSON object that satisfies the contract, or None."""
    decoder = json.JSONDecoder()
    found = None
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            data, _ = decoder.raw_decode(text[start:])
        except (ValueError, json.JSONDecodeError):
            continue
        action = str(data.get("action", "")).strip().lower()
        if action not in ACTIONS:
            continue
        if action in ("jaw", "done"):
            found = {"action": action}
            continue
        point = data.get("object")
        if (isinstance(point, list) and len(point) == 2
                and all(isinstance(value, (int, float)) for value in point)
                and 0 <= point[0] < SIZE and 0 <= point[1] < SIZE):
            found = {"action": action, "object": [float(point[0]), float(point[1])]}
    return found


def first_decision(row: dict) -> tuple[dict, dict]:
    """The prompt before the first answer, and the label it should get."""
    messages = row["messages"]
    prompt = []
    for message in messages[:2]:
        content = []
        for part in message["content"]:
            if part.get("type") == "image":
                content.append({"type": "image"})
            else:
                content.append(part)
        prompt.append({"role": message["role"], "content": content})
    label = None
    for message in messages[2:]:
        if message["role"] == "assistant":
            label = parse_answer(message["content"][0]["text"])
            break
    return {"prompt": prompt, "images": [payload(part) for part in messages[1]["content"]
                                         if part.get("type") == "image"]}, label


def score_slice(model, processor, items: list, device: str, torch) -> dict:
    """Action match and pixel error over one slice of held-out rows."""
    matches, errors, usable = 0, [], 0
    for item, label in items:
        text = processor.apply_chat_template(item["prompt"], add_generation_prompt=True,
                                             tokenize=False)
        inputs = processor(text=[text], images=[item["images"]],
                           return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        answer = processor.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:],
                                            skip_special_tokens=False)
        got = parse_answer(answer)
        if got is None:
            continue
        usable += 1
        if got["action"] == label["action"]:
            matches += 1
        if "object" in got and "object" in label:
            errors.append(float(((got["object"][0] - label["object"][0]) ** 2
                                 + (got["object"][1] - label["object"][1]) ** 2) ** 0.5))
    return {
        "rows": len(items),
        "usable_pct": round(100.0 * usable / max(1, len(items)), 1),
        "action_match_pct": round(100.0 * matches / max(1, len(items)), 1),
        "pixel_mean": round(statistics.mean(errors), 1) if errors else None,
        "pixel_median": round(statistics.median(errors), 1) if errors else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="", help="a model or adapter to score")
    parser.add_argument("--base", default="", help="the base model, scored the same way")
    parser.add_argument("--data", default="styal/Armstral-3B-pointing-multiturn")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=20, help="rows per slice")
    parser.add_argument("--slices", type=int, default=3,
                        help="independent slices, reported separately and averaged")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    if not args.model and not args.base:
        parser.error("give --model, --base, or both")

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    rows = load_rows(args.data, args.split)
    print(f"{len(rows)} rows from {args.data} {args.split}", flush=True)
    slices = []
    for index in range(max(1, args.slices)):
        start = index * args.limit
        part = [first_decision(row) for row in rows[start:start + args.limit]]
        part = [item for item in part if item[1] is not None]
        slices.append(part)
        print(f"slice {index}: {len(part)} rows from row {start}", flush=True)

    results = {}
    for name in [value for value in (args.base, args.model) if value]:
        print(f"\n=== {name} ===", flush=True)
        processor = AutoProcessor.from_pretrained(name, fix_mistral_regex=True)
        model = AutoModelForImageTextToText.from_pretrained(
            name, dtype=torch.bfloat16).to(args.device).eval()
        per_slice = []
        for index, items in enumerate(slices):
            result = score_slice(model, processor, items, args.device, torch)
            per_slice.append(result)
            print(f"  slice {index}: {json.dumps(result)}", flush=True)

        def mean_of(key: str):
            values = [item[key] for item in per_slice if item[key] is not None]
            return round(statistics.mean(values), 1) if values else None

        results[name] = {
            "slices": per_slice,
            "rows": sum(item["rows"] for item in per_slice),
            "usable_pct": mean_of("usable_pct"),
            "action_match_pct": mean_of("action_match_pct"),
            "pixel_mean": mean_of("pixel_mean"),
            "pixel_median": mean_of("pixel_median"),
        }
        print(json.dumps(results[name], indent=1), flush=True)
        del model

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1) + "\n")
    print("\n=== summary ===")
    for name, value in results.items():
        print(f"{name}: action match {value['action_match_pct']}%, "
              f"pixel mean {value['pixel_mean']}, usable {value['usable_pct']}%, "
              f"{value['rows']} rows over {len(value['slices'])} slices")


if __name__ == "__main__":
    sys.exit(main())
