"""Two-stage pointing: point once, then re-point in a zoomed crop around that point.

The first answer locates the target to within the model's full-frame error. The second
answer sees a 320 pixel window around that point enlarged to 640, so the same relative
error covers half the distance. The second answer is mapped back to full-frame pixels and
compared with the single-shot answer on the same decision.

    python tools/eval_zoom.py --data /data --model styal/pointing-halo-multiturn-1e-merged \
        --limit 120 --out /tmp/zoom
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from tools.eval_multiturn import distance, image_paths, prompt_of, records_for
from vla.policy import VlmPolicy
from vla.primitives import parse_primitive

SIZE = 640
ZOOM_PROMPT = ("\nThis image is a {factor:.1f} times zoom of the area around your previous "
               "point. Give the exact pixel in this zoomed image where the jaw tip should go.")


def crop_box(centre: tuple[float, float], window: int, size: int = SIZE) -> tuple[int, int, int]:
    """A square window of `window` pixels, kept inside the frame."""
    half = window // 2
    x0 = int(round(centre[0])) - half
    y0 = int(round(centre[1])) - half
    x0 = max(0, min(size - window, x0))
    y0 = max(0, min(size - window, y0))
    return x0, y0, window


def to_crop(pixel: tuple[float, float], box: tuple[int, int, int],
            size: int = SIZE) -> tuple[float, float]:
    x0, y0, window = box
    scale = size / window
    return (pixel[0] - x0) * scale, (pixel[1] - y0) * scale


def from_crop(pixel: tuple[float, float], box: tuple[int, int, int],
              size: int = SIZE) -> tuple[float, float]:
    x0, y0, window = box
    scale = window / size
    return x0 + pixel[0] * scale, y0 + pixel[1] * scale


def zoomed(image: Image.Image, box: tuple[int, int, int], size: int = SIZE) -> Image.Image:
    x0, y0, window = box
    return image.crop((x0, y0, x0 + window, y0 + window)).resize(
        (size, size), Image.BICUBIC)


def second_pass(policy, record: dict, first: tuple[float, float],
                window: int) -> str:
    box = crop_box(first, window)
    images = list(record["images"])
    images[-1] = zoomed(images[-1], box)
    conversation = json.loads(json.dumps(record["conversation"]))
    for part in reversed(conversation[-1]["content"]):
        if part["type"] == "text":
            part["text"] += ZOOM_PROMPT.format(factor=SIZE / window)
            break
    return policy(images, conversation, max_new_tokens=192)


def score(policy, data: Path, rows: list[dict], window: int, batch: int) -> dict:
    records = records_for(rows, data)
    single = []
    for start in range(0, len(records), max(1, batch)):
        chunk = records[start:start + max(1, batch)]
        single.extend(policy.batch([(item["images"], item["conversation"])
                                    for item in chunk], max_new_tokens=192))
        print(f"single {min(start + len(chunk), len(records))}/{len(records)}", flush=True)
    zoomed_errors, single_errors, actions, unusable = [], [], 0, 0
    for record, answer in zip(records, single):
        parsed = parse_primitive(answer)
        if not parsed.usable or parsed.primitive.object is None:
            unusable += 1
            continue
        actions += 1
        single_errors.append(distance(parsed.primitive.object, record["target"]))
        second = parse_primitive(second_pass(policy, record, parsed.primitive.object, window))
        if not second.usable or second.primitive.object is None:
            zoomed_errors.append(distance(parsed.primitive.object, record["target"]))
            continue
        box = crop_box(parsed.primitive.object, window)
        mapped = from_crop(second.primitive.object, box)
        zoomed_errors.append(distance(mapped, record["target"]))
        if actions % 20 == 0:
            print(f"zoom {actions} decisions", flush=True)
    clean = [(a, b) for a, b in zip(single_errors, zoomed_errors) if a is not None]
    single_ok = [a for a, _ in clean]
    zoom_ok = [b for _, b in clean]
    return {
        "decisions": len(records),
        "scored": len(clean),
        "unusable_first_pass": unusable,
        "window": window,
        "single_mean": round(statistics.mean(single_ok), 1) if single_ok else None,
        "single_p90": round(float(np.percentile(single_ok, 90)), 1) if single_ok else None,
        "zoom_mean": round(statistics.mean(zoom_ok), 1) if zoom_ok else None,
        "zoom_p90": round(float(np.percentile(zoom_ok, 90)), 1) if zoom_ok else None,
        "improved_pct": round(100 * np.mean([b < a for a, b in clean]), 1) if clean else None,
        "gain_pct": round(100 * (statistics.mean(zoom_ok) - statistics.mean(single_ok))
                          / statistics.mean(single_ok), 1) if clean else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--window", type=int, default=320)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    data = Path(args.data)
    rows = [json.loads(line) for line in
            (data / f"{args.split}.jsonl").read_text().splitlines()][:args.limit]
    print(f"{len(rows)} episodes, window {args.window}, model {args.model}", flush=True)
    policy = VlmPolicy(args.model, device=args.device, max_new_tokens=192)
    result = {"model": args.model, "split": args.split,
              "summary": score(policy, data, rows, args.window, args.batch)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
