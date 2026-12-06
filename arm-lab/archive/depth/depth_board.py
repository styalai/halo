"""A page of samples from `styal/visual-basics`, each beside its Depth Pro 2 depth.

Streams a handful of rows out of the dataset (it is one 494 MB jsonl, so this seeks rather
than downloads it), runs the local Depth Pro 2 (S) on each image, and writes one
self-contained HTML file with the two pictures side by side — nothing to serve, nothing to
install to look at it.

    depthpro2-s/.venv/bin/python tools/depth_board.py --count 10
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WEIGHTS = ROOT / "depthpro2-s"
CACHE = ROOT / "data" / "visual-basics-samples"
DATASET = "datasets/styal/visual-basics/train.jsonl"
FOVY = 61.2                     # degrees, the simulator's wrist camera


def samples(count: int, refresh: bool = False) -> list[dict]:
    """Rows spread across the file, kept on disk after the first fetch.

    The dataset is one 494 MB jsonl behind the Hub, and the network is not always there
    when a new depth model wants the same pictures. The samples are small, so they are
    written down once and read back offline afterwards.
    """
    from PIL import Image

    index = CACHE / "index.json"
    if index.exists() and not refresh:
        rows = json.loads(index.read_text())
        if len(rows) >= count:
            return [{"image": Image.open(CACHE / row["file"]).convert("RGB"),
                     "question": row["question"], "answer": row["answer"],
                     "episode": row["episode"]} for row in rows[:count]]

    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    with fs.open(DATASET, "rb") as handle:
        size = fs.info(DATASET)["size"]
        found: list[dict] = []
        for step in range(count * 2):
            if len(found) >= count:
                break
            offset = int(size * step / (count * 2))
            handle.seek(offset)
            handle.readline()               # finish the line the seek landed inside
            line = handle.readline()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            image, question = first_image(row)
            if image is None:
                continue
            found.append({"image": image, "question": question,
                          "answer": first_answer(row), "episode": row.get("episode")})
        if found:
            CACHE.mkdir(parents=True, exist_ok=True)
            for number, row in enumerate(found):
                row["image"].save(CACHE / f"{number:02d}.jpg", quality=92)
            index.write_text(json.dumps([{"file": f"{number:02d}.jpg",
                                          "question": row["question"],
                                          "answer": row["answer"],
                                          "episode": row["episode"]}
                                         for number, row in enumerate(found)], indent=1))
            print(f"kept {len(found)} samples in {CACHE}", flush=True)
        return found


def from_board(path: Path) -> list[dict]:
    """Samples and captions out of a board that was already built.

    The dataset lives behind the Hub, and when the network is down — or busy downloading
    something that matters more — a board made earlier still holds the ten pictures it was
    made from. Reading them back means a new depth model can be compared on exactly the
    same samples, offline.
    """
    import base64
    import io
    import re

    from PIL import Image

    html = path.read_text()
    rows = []
    for block in html.split("<figure>")[1:]:
        images = re.findall(r'src="data:image/jpeg;base64,([^"]+)"', block)
        if len(images) < 2:
            continue
        question = re.search(r'<span class="q">(.*?)</span>', block, re.S)
        answer = re.search(r'<span class="a">(.*?)</span>', block, re.S)
        head = re.search(r"<b>#(\d+)</b> · episode (-?\d+) · (\d+×\d+)", block)
        rows.append({
            "image": Image.open(io.BytesIO(base64.b64decode(images[0]))).convert("RGB"),
            "question": _unescape(question.group(1).strip()) if question else "",
            "answer": _unescape(answer.group(1).strip()) if answer else "",
            "episode": int(head.group(2)) if head else 0,
        })
    return rows


def _unescape(text: str) -> str:
    return text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


def first_image(row: dict):
    for message in row.get("messages", []):
        for item in message.get("content", []):
            if item.get("type") == "image":
                data = item.get("image") or ""
                if isinstance(data, str) and data.startswith("data:image"):
                    from PIL import Image

                    payload = data.split(",", 1)[1]
                    return Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB"), \
                        _text(message)
    return None, ""


def _text(message: dict) -> str:
    return " ".join(str(item.get("text", "")) for item in message.get("content", [])
                    if item.get("type") == "text").strip()


def first_answer(row: dict) -> str:
    for message in row.get("messages", []):
        if message.get("role") == "assistant":
            return _text(message)
    return ""


def depth_colour(depth) -> "Image":
    """Near in red, far in blue, scaled to this image's own range."""
    import numpy as np
    from PIL import Image

    depth = np.where(np.isfinite(depth), depth, np.nan)
    near, far = np.nanpercentile(depth, 2), np.nanpercentile(depth, 98)
    value = np.clip((np.nan_to_num(depth, nan=far) - near) / max(far - near, 1e-6), 0.0, 1.0)
    red = np.clip(1.5 - 3.0 * value, 0.0, 1.0)
    blue = np.clip(3.0 * value - 1.5, 0.0, 1.0)
    green = np.clip(1.5 - 3.0 * np.abs(value - 0.5), 0.0, 1.0)
    return Image.fromarray((np.stack([red, green, blue], axis=-1) * 255).astype(np.uint8)), near, far


def data_uri(image, quality: int = 88) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--from-html", default="",
                        help="read the samples out of an existing board instead of the Hub")
    parser.add_argument("--refresh", action="store_true",
                        help="fetch the samples again instead of reading the ones on disk")
    parser.add_argument("--weights", default=str(WEIGHTS),
                        help="a local Depth Pro 2 folder: depthpro2-s, depthpro2-b, ...")
    parser.add_argument("--out", default=str(ROOT / "depth-board.html"))
    args = parser.parse_args()

    import numpy as np
    import torch
    from depth_pro_2.model import DepthPro2, to_normalized_tensor

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    weights = Path(args.weights).expanduser()
    print(f"loading {weights.name} on {device} ...", flush=True)
    model = DepthPro2.from_pretrained(str(weights), precision=torch.float32).to(device).eval()
    transform = partial(to_normalized_tensor, device=device)

    rows = (from_board(Path(args.from_html)) if args.from_html
            else samples(args.count, args.refresh))
    print(f"{len(rows)} samples", flush=True)

    cards = []
    for index, row in enumerate(rows):
        image, question, answer = row["image"], row["question"], row["answer"]
        width, height = image.size
        f_px = (height / 2.0) / np.tan(np.radians(FOVY) / 2.0)
        with torch.no_grad():
            depth = model.infer(transform(np.array(image)), f_px=f_px)["depth"]
        depth = depth.detach().cpu().numpy().astype(np.float32)
        colour, near, far = depth_colour(depth)
        cards.append({
            "index": index + 1,
            "episode": row["episode"],
            "question": question,
            "answer": answer,
            "image": data_uri(image),
            "depth": data_uri(colour.resize(image.size)),
            "range": f"{near:.2f} – {far:.2f} m",
            "size": f"{width}×{height}, f={f_px:.0f} px",
        })
        print(f"  {index + 1:2d}  {width}×{height}  depth {near:.2f}–{far:.2f} m  "
              f"{question[:50]!r}", flush=True)

    Path(args.out).write_text(page(cards, weights.name))
    print(f"\nwrote {args.out}  ({Path(args.out).stat().st_size / 1e6:.1f} MB)")


def page(cards: list[dict], model: str = "depthpro2-s") -> str:
    body = "\n".join(f"""
      <figure>
        <div class="pair">
          <img src="{card['image']}" alt="sample {card['index']}">
          <img src="{card['depth']}" alt="depth {card['index']}">
        </div>
        <figcaption>
          <b>#{card['index']}</b> · episode {card['episode']} · {card['size']} · depth
          {card['range']}<br>
          <span class="q">{html_escape(card['question'])}</span><br>
          <span class="a">{html_escape(card['answer'])}</span>
        </figcaption>
      </figure>""" for card in cards)
    return f"""<!doctype html>
<meta charset="utf-8">
<title>visual-basics · {model}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin: 0; padding: 28px; background: #0e1116; color: #d8dee9;
          font: 14px/1.45 -apple-system, system-ui, sans-serif; }}
  h1 {{ font-size: 18px; font-weight: 600; margin: 0 0 4px; }}
  p.sub {{ margin: 0 0 24px; color: #8b95a5; }}
  .grid {{ display: grid; gap: 26px; grid-template-columns: repeat(auto-fill, minmax(430px, 1fr)); }}
  figure {{ margin: 0; background: #151a22; border: 1px solid #232a35; border-radius: 10px;
            overflow: hidden; }}
  .pair {{ display: grid; grid-template-columns: 1fr 1fr; }}
  .pair img {{ width: 100%; display: block; }}
  figcaption {{ padding: 10px 12px 12px; font-size: 12.5px; color: #8b95a5; }}
  .q {{ color: #cfd6e3; }}
  .a {{ color: #6fbf8f; }}
  .legend {{ display: flex; gap: 16px; align-items: center; margin-bottom: 18px; font-size: 12.5px; }}
  .bar {{ height: 10px; width: 160px; border-radius: 3px;
          background: linear-gradient(90deg, #ff1a1a, #ffd400, #00c853, #0a84ff); }}
</style>
<h1>styal/visual-basics · image and {model} depth</h1>
<p class="sub">left: the camera frame the model sees · right: the depth it reports, near red,
far blue, scaled to each image · {len(cards)} samples streamed from the dataset</p>
<p class="sub">The scale is the model's, and on these synthetic renders it is wrong: the bench is
roughly 0.5 m below the camera and the model reports metres of room. Judge the shapes, not the
distances.</p>
<div class="legend"><div class="bar"></div><span>near → far</span></div>
<div class="grid">{body}</div>
"""


def html_escape(text: str) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


if __name__ == "__main__":
    main()
