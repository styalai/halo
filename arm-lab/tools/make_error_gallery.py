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
"""One page of the held-out frames the pointer misses most.

Score full frames with the site prompt, keep the worst few, and show each one with the
true pixel in green, the answer in red and the miss in pixels. A table hides the pattern;
six thumbnails show whether the misses share a colour, a feature or a corner of the frame.

    ./.venv/bin/python tools/make_error_gallery.py --adapter styal/visual-pointing-lora-v3 \
        --scan 24 --show 6
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from tools.answer_formats import format_for, parse, system_prompt
from vla.policy import VlmPolicy

ROOT = Path(__file__).resolve().parents[1] / "data" / "visual-pointing-v3-mix"
OUT = Path(__file__).resolve().parents[1] / "data" / "error-gallery"
SIZE = 640
SITE_SYSTEM = system_prompt(format_for(5), 0)


def load_rows(root: Path, scan: int, distinct: bool = False) -> list[dict]:
    """``distinct`` keeps one row per frame: the split asks about a dozen features per image,
    so a plain slice measures a handful of scenes and reports it as a large sample."""
    rows = [json.loads(line) for line in
            (root / "validation.jsonl").read_text().splitlines()]
    full = [row for row in rows if row.get("point") is not None and not row.get("crop_size")]
    if not distinct:
        return full[:scan]
    seen, picked = set(), []
    for row in full:
        if row["image"] in seen:
            continue
        seen.add(row["image"])
        picked.append(row)
        if len(picked) == scan:
            break
    return picked


def conversation(instruction: str) -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": SITE_SYSTEM}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Task: " + instruction},
        ]},
    ]


def score(policy, rows: list[dict], root: Path) -> list[dict]:
    results = []
    for index, row in enumerate(rows):
        image = Image.open(root / row["image"]).convert("RGB")
        if image.size != (SIZE, SIZE):
            image = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        answer = policy([image], conversation(row["instruction"]))
        point = parse(answer, "col")
        item = {"index": index, "instruction": row["instruction"],
                "image": row["image"], "answer": answer.strip()[:160],
                "shape": row.get("shape"), "colour": row.get("colour"),
                "size": row.get("size"), "feature": row.get("feature"),
                "answer_key": row.get("answer_key"),
                "truth": [int(value) for value in row["point"]],
                "predicted": None, "distance": None}
        if point is not None:
            predicted = [int(round(point[0])), int(round(point[1]))]
            item["predicted"] = predicted
            item["distance"] = round(float(np.hypot(predicted[0] - row["point"][0],
                                                    predicted[1] - row["point"][1])), 1)
        results.append(item)
        print(f"{index:3d} {item['feature'] or '':16} {row['instruction'][:44]:44} "
              f"-> {item['predicted']} {item['distance']}", flush=True)
    return results


def worst(results: list[dict], count: int) -> list[dict]:
    """The highest misses first; a row without a pixel counts as the worst there is."""
    ordered = sorted(results, key=lambda item: (item["distance"] is not None,
                                                -(item["distance"] or 0.0)))
    return ordered[:count]


def summarise(results: list[dict]) -> dict:
    values = [item["distance"] for item in results if item["distance"] is not None]
    if not values:
        return {"n": 0, "misses": len(results)}
    array = np.asarray(values)
    return {"n": int(array.size), "misses": len(results) - int(array.size),
            "mean": round(float(array.mean()), 1),
            "median": round(float(np.median(array)), 1),
            "p90": round(float(np.percentile(array, 90)), 1)}


def page(items: list[dict], summary: dict, adapter: str, scanned: int) -> str:
    cards = []
    for item in items:
        truth = item["truth"]
        tx, ty = truth
        marks = (f'<circle cx="{tx}" cy="{ty}" r="3" fill="#3ddc84"/>'
                 f'<circle cx="{tx}" cy="{ty}" r="9" fill="none" stroke="#3ddc84" '
                 f'stroke-width="3"/>')
        if item["predicted"] is not None:
            px, py = item["predicted"]
            marks = (f'<line x1="{tx}" y1="{ty}" x2="{px}" y2="{py}" stroke="#ffd400" '
                     f'stroke-width="2" stroke-dasharray="6 4"/>' + marks
                     + f'<circle cx="{px}" cy="{py}" r="3" fill="#ff2d55"/>'
                     f'<circle cx="{px}" cy="{py}" r="9" fill="none" stroke="#ff2d55" '
                     f'stroke-width="3"/>')
            answered = f"answered [{px}, {py}]"
        else:
            answered = "answered nothing"
        cards.append(f"""
<article>
  <div class="frame">
    <img src="{html.escape(item['image'])}" alt="">
    <svg viewBox="0 0 640 640">{marks}</svg>
  </div>
  <div class="body">
    <div class="miss">{item['distance'] if item['distance'] is not None else 'no pixel'} px</div>
    <h2>{html.escape(item['instruction'])}</h2>
    <p class="meta">
      {html.escape(str(item['size']))} {html.escape(str(item['colour']))}
      {html.escape(str(item['shape']))} · {html.escape(str(item['feature']))}
      · asked as <code>{html.escape(str(item['answer_key']))}</code>
    </p>
    <p class="meta">true [{tx}, {ty}] · {answered}</p>
    <code>{html.escape(item['answer'])}</code>
  </div>
</article>""")
    return f"""<!doctype html>
<meta charset="utf-8">
<title>worst pointing misses</title>
<style>
 body {{ margin:0; background:#0d0f14; color:#d8dee9; font:13px/1.5 system-ui,sans-serif; }}
 header {{ padding:22px 26px; border-bottom:1px solid #232838; }}
 h1 {{ margin:0 0 6px; font-size:20px; }}
 header p {{ color:#9aa3b8; margin:4px 0; }}
 main {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(340px,1fr)); gap:18px;
   padding:20px 26px 40px; }}
 article {{ background:#151a22; border:1px solid #232a35; border-radius:10px; overflow:hidden; }}
 .frame {{ position:relative; background:#000; aspect-ratio:1; }}
 .frame img {{ display:block; width:100%; height:100%; object-fit:contain; }}
 .frame svg {{ position:absolute; inset:0; width:100%; height:100%; }}
 .body {{ padding:11px 13px 13px; }}
 .miss {{ color:#ff8fa8; font:12px/1.4 ui-monospace,monospace; }}
 h2 {{ font-size:13px; margin:4px 0 6px; }}
 .meta {{ color:#9aa3b8; margin:3px 0; font-size:11px; }}
 code {{ display:block; margin-top:8px; color:#ffd400; font-size:11px; word-break:break-all; }}
</style>
<header>
  <h1>worst pointing misses</h1>
  <p>{html.escape(adapter)} · {scanned} held-out full frames, asked as
     <code>{{"col": u, "row": v}}</code></p>
  <p>mean {summary.get('mean')} px · median {summary.get('median')} px ·
     p90 {summary.get('p90')} px · {summary.get('misses')} without a pixel</p>
  <p>green = true pixel · red = answer · yellow line = the miss</p>
</header>
<main>{''.join(cards)}</main>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="styal/visual-pointing-lora-v3")
    parser.add_argument("--rows", default=str(ROOT))
    parser.add_argument("--scan", type=int, default=24)
    parser.add_argument("--distinct", action="store_true",
                        help="one row per frame, so the mean is over scenes and not over questions")
    parser.add_argument("--show", type=int, default=6)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    root, out = Path(args.rows), Path(args.out)
    device = args.device
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "mps"
    rows = load_rows(root, args.scan, args.distinct)
    print(f"{len(rows)} full held-out rows on {device}", flush=True)
    policy = VlmPolicy(args.adapter, device=device, max_new_tokens=160)
    results = score(policy, rows, root)
    summary = summarise(results)
    items = worst(results, args.show)
    out.mkdir(parents=True, exist_ok=True)
    for item in items:
        source = root / item["image"]
        target = out / Path(item["image"]).name
        if not target.exists():
            target.write_bytes(source.read_bytes())
        item["image"] = Path(item["image"]).name
    (out / "index.html").write_text(page(items, summary, args.adapter, len(rows)))
    (out / "rows.json").write_text(json.dumps(
        {"adapter": args.adapter, "summary": summary, "worst": items,
         "scored": results}, indent=1) + "\n")
    print(f"\n{summary}", flush=True)
    print(f"open {out / 'index.html'}")


if __name__ == "__main__":
    main()
