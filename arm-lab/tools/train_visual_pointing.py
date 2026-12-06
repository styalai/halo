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
"""LoRA SFT on styal/visual-pointing-mix and mean pixel-distance evaluation.

The training target is the exact integer point, written in whichever answer shape the
row's system prompt asks for. Every evaluation reports the mean, median and 90th
percentile Euclidean pixel distance between the predicted point and the simulator label.

    d=$(mktemp -d); mkdir -p "$d/tools"
    cp tools/train_visual_pointing.py "$d/"; cp tools/answer_formats.py "$d/tools/"
    hf jobs run --flavor rtx-pro-6000 --timeout 70m --secrets HF_TOKEN \
      -v "$d:/code" -v hf://datasets/styal/visual-pointing-mix:/data \
      ghcr.io/astral-sh/uv:python3.12-bookworm \
      uv run /code/train_visual_pointing.py --root /data --epochs 1
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

from tools.answer_formats import parse

SIZE = 640

SYSTEM = """You are the pointing module of a 6-DOF SO-101 arm. One fixed camera looks at a
table with small objects. The image is 640 by 640 pixels.

Objects may be a cube, slab, prism or cylinder, in red, green, blue, yellow,
orange or purple, and small, medium or large.

Find the exact pixel where the jaw tip must go. The request may name the object
centre, its top tip, its closest corner, its top centre or the closest point on
its top rim.

Answer with exactly one JSON object on its own line, in this shape:

{"point": [u, v]}

The two numbers are the pixel column and row, both integers from 0 to 639:
column 0 is the left edge, row 0 the top edge. Use two integers and no decimals.
Write no other text."""


def parse_point(text: str, expected: str | None = None):
    return parse(text, expected)


def conversation(system: str, instruction: str) -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": "Task: " + instruction},
        ]},
    ]


def prompt_text(processor, system: str, instruction: str) -> str:
    return processor.apply_chat_template(
        conversation(system, instruction), add_generation_prompt=True, tokenize=False)


def load_image(path: Path) -> Image.Image:
    """Every row's image at 640 by 640, because a batch stacks them into one tensor."""
    image = Image.open(path).convert("RGB")
    if image.size != (SIZE, SIZE):
        image = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    return image


def training_batch(processor, tokenizer, rows, root: Path, device: str):
    images = [load_image(root / row["image"]) for row in rows]
    prompts = [prompt_text(processor, row.get("system", SYSTEM), row["instruction"])
               for row in rows]
    fulls = [prompt + row["target"] + tokenizer.eos_token
             for prompt, row in zip(prompts, rows)]
    encoded = processor(text=fulls, images=images, return_tensors="pt", padding=True)
    prompt_lengths = processor(
        text=prompts, images=images, return_tensors="pt",
        padding=True)["attention_mask"].sum(dim=1).tolist()
    labels = encoded["input_ids"].clone()
    for index, length in enumerate(prompt_lengths):
        labels[index, :length] = -100
    labels[encoded["attention_mask"] == 0] = -100
    encoded["labels"] = labels
    return {key: value.to(device) for key, value in encoded.items()}


PENALTY = 640.0  # a missed answer costs one image width, so a miss cannot flatter a mean


def evaluate(model, processor, tokenizer, rows, root: Path, device: str,
             limit: int) -> dict:
    model.eval()
    distances, dxs, dys = [], [], []
    global_distances, global_dxs, global_dys = [], [], []
    misses = 0
    for row in rows[:limit]:
        image = load_image(root / row["image"])
        prompt = prompt_text(processor, row.get("system", SYSTEM), row["instruction"])
        inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        text = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True)
        point = parse_point(text, row.get("answer_key"))
        if point is None:
            misses += 1
            global_distances.append(PENALTY)
            global_dxs.append(0.0)
            global_dys.append(0.0)
            continue
        target = np.asarray(row["point"], dtype=float)
        distances.append(float(np.linalg.norm(point - target)))
        dxs.append(float(point[0] - target[0]))
        dys.append(float(point[1] - target[1]))
        if row.get("crop_size"):
            scale = float(row["crop_size"]) / 640.0
            origin = np.asarray(row["crop_origin"], dtype=float)
            global_point = origin + np.asarray(point) * scale
            global_target = np.asarray(row["point_global"], dtype=float)
        else:
            global_point = np.asarray(point)
            global_target = target
        global_distances.append(float(np.linalg.norm(global_point - global_target)))
        global_dxs.append(float(global_point[0] - global_target[0]))
        global_dys.append(float(global_point[1] - global_target[1]))
    values = np.asarray([value for value in distances if np.isfinite(value)])
    if values.size == 0:
        penalty = float(np.mean(global_distances)) if global_distances else PENALTY
        return {"n": 0, "misses": misses, "mean": None, "median": None, "p90": None,
                "dx": None, "dy": None, "abs_dx": None, "abs_dy": None,
                "mean_global": round(penalty, 3),
                "median_global": round(penalty, 3), "p90_global": round(penalty, 3),
                "dx_global": 0.0, "dy_global": 0.0,
                "abs_dx_global": 0.0, "abs_dy_global": 0.0}
    dx, dy = np.asarray(dxs), np.asarray(dys)
    gdx, gdy = np.asarray(global_dxs), np.asarray(global_dys)
    gvalues = np.asarray(global_distances)
    return {"n": int(values.size), "misses": misses,
            "mean": round(float(values.mean()), 3),
            "median": round(float(np.median(values)), 3),
            "p90": round(float(np.percentile(values, 90)), 3),
            "dx": round(float(dx.mean()), 3), "dy": round(float(dy.mean()), 3),
            "abs_dx": round(float(np.abs(dx).mean()), 3),
            "abs_dy": round(float(np.abs(dy).mean()), 3),
            "mean_global": round(float(gvalues.mean()), 3),
            "median_global": round(float(np.median(gvalues)), 3),
            "p90_global": round(float(np.percentile(gvalues, 90)), 3),
            "dx_global": round(float(gdx.mean()), 3),
            "dy_global": round(float(gdy.mean()), 3),
            "abs_dx_global": round(float(np.abs(gdx).mean()), 3),
            "abs_dy_global": round(float(np.abs(gdy).mean()), 3)}


def batch_rows(train: list[dict], step: int, size: int) -> list[dict]:
    """The rows for one step, wrapping so an epoch boundary never leaves a short batch."""
    start = step * size
    return [train[(start + index) % len(train)] for index in range(size)]


def filter_rows(train: list[dict], val: list[dict], only_shape: str | None = None,
                drop_describe: bool = False, only_full: bool = False):
    """The rows a run trains and scores on, after the optional filters."""
    if drop_describe:
        train = [row for row in train if row.get("point") is not None]
    if only_shape:
        train = [row for row in train if row.get("answer_key", "point") == only_shape
                 and row.get("point") is not None]
        val = [row for row in val if row.get("answer_key", "point") == only_shape
               and row.get("point") is not None]
    if only_full:
        train = [row for row in train if not row.get("crop_size")]
        val = [row for row in val if not row.get("crop_size")]
    return train, val


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="styal/visual-pointing-mix")
    parser.add_argument("--root", default=None,
                        help="local dataset root, such as a mounted volume; skips the download")
    parser.add_argument("--model", default="mistralai/Ministral-3-3B-Reasoning-2512")
    parser.add_argument("--repo", default="styal/visual-pointing-lora-mix")
    parser.add_argument("--max-steps", type=int, default=2200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=None,
                        help="train this many passes over the train split")
    parser.add_argument("--max-minutes", type=float, default=50.0)
    parser.add_argument("--eval-rows", type=int, default=24)
    parser.add_argument("--log-fraction", type=float, default=0.05,
                        help="log once per this share of an epoch")
    parser.add_argument("--log-eval-rows", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--vision-lr", type=float, default=1e-5)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--init-adapter", default=None,
                        help="continue from this adapter instead of starting a new one")
    parser.add_argument("--only-shape", default=None,
                        help="train and score only rows with this answer_key")
    parser.add_argument("--drop-describe", action="store_true",
                        help="drop the description rows, keeping point rows only")
    parser.add_argument("--only-full", action="store_true",
                        help="drop the crop rows, keeping full frames only")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps"
    print(f"device {device}: {torch.cuda.get_device_name(0) if device == 'cuda' else ''}",
          flush=True)
    root = (Path(args.root) if args.root
            else Path(snapshot_download(args.dataset, repo_type="dataset")))
    print(f"dataset root {root}", flush=True)
    train = [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]
    val_all = [json.loads(line) for line in (root / "validation.jsonl").read_text().splitlines()]
    for row in train + val_all:
        # A contract row carries its answer as text; the label inside it is what the
        # evaluation scores, so read it once here.
        if row.get("point") is None and str(row.get("target", "")).startswith("{"):
            try:
                label = json.loads(row["target"])
            except json.JSONDecodeError:
                continue
            if isinstance(label, dict) and "object" in label:
                row["point"] = label["object"]
                row["action"] = label.get("action")
                row["toward"] = label.get("toward")
    val = [row for row in val_all if row.get("point") is not None]
    train, val = filter_rows(train, val, only_shape=args.only_shape,
                             drop_describe=args.drop_describe,
                             only_full=args.only_full)
    if not train:
        raise SystemExit("the filters left no training rows")
    steps_per_epoch = max(1, -(-len(train) // args.batch_size))
    if args.epochs is not None:
        args.max_steps = int(round(steps_per_epoch * args.epochs))
    log_every = max(1, int(round(steps_per_epoch * args.log_fraction)))
    print(f"dataset: {len(train)} train, {len(val)} point validation "
          f"({len(val_all)} total); batch {args.batch_size}, "
          f"{steps_per_epoch} steps per epoch, target {args.max_steps} steps, "
          f"log every {log_every} steps", flush=True)

    processor = AutoProcessor.from_pretrained(args.model, fix_mistral_regex=True)
    processor.image_processor.size = {"longest_edge": 640}
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device)
    if args.init_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        print(f"continuing from {args.init_adapter}", flush=True)
    baseline = evaluate(model, processor, tokenizer, val, root, device, args.eval_rows)
    print(f"BASELINE_DISTANCE {json.dumps(baseline)}", flush=True)

    lora = LoraConfig(
        r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=(r".*(vision_tower\.transformer\.layers\.\d+\.attention\."
                        r"(q_proj|k_proj|v_proj|o_proj)|"
                        r"language_model\.layers\.\d+\."
                        r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
                        r"mlp\.(gate_proj|up_proj|down_proj)))"))
    if not args.init_adapter:
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.train()
    vision_parameters = [parameter for name, parameter in model.named_parameters()
                         if parameter.requires_grad and "vision_tower" in name]
    language_parameters = [parameter for name, parameter in model.named_parameters()
                           if parameter.requires_grad and "vision_tower" not in name]
    print(f"trainable: vision {sum(p.numel() for p in vision_parameters):,}, "
          f"language {sum(p.numel() for p in language_parameters):,}", flush=True)
    optimizer = torch.optim.AdamW([
        {"params": vision_parameters, "lr": args.vision_lr},
        {"params": language_parameters, "lr": args.lr},
    ])
    started = time.time()
    losses = []
    window_losses = []
    history = []
    step = 0
    best_mean = (baseline["mean_global"] if baseline["mean_global"] is not None
                 else float("inf"))
    best_step = 0
    best_metrics = None
    best_dir = Path("/tmp/visual-pointing-lora-best")

    def log(step: int) -> None:
        nonlocal best_mean, best_step, best_metrics
        average_loss = float(np.mean(window_losses)) if window_losses else float("nan")
        window_losses.clear()
        current = evaluate(model, processor, tokenizer, val, root, device,
                           args.log_eval_rows)
        local = current["mean"] if current["mean"] is not None else 0.0
        print(f"LOG step {step} epoch {step / steps_per_epoch:.2f} "
              f"avg_loss {average_loss:.4f} "
              f"dist {current['mean_global']:.2f} px "
              f"median {current['median_global']:.2f} p90 {current['p90_global']:.2f} "
              f"miss {current['misses']} "
              f"dx {current['dx_global']:+.2f} dy {current['dy_global']:+.2f} "
              f"(local {local:.2f}) "
              f"elapsed {time.time() - started:.0f}s", flush=True)
        history.append({"step": step, "avg_loss": round(average_loss, 4),
                        "distance": current})
        if current["mean_global"] is not None and current["mean_global"] < best_mean:
            best_mean, best_step = current["mean_global"], step
            best_metrics = current
            model.save_pretrained(best_dir)
            (best_dir / "metrics.json").write_text(json.dumps({
                "step": step, "distance": current}, indent=1) + "\n")
            print(f"BEST step {step} mean {best_mean:.2f} px", flush=True)
        model.train()

    while step < args.max_steps and time.time() - started < args.max_minutes * 60:
        rows = batch_rows(train, step, args.batch_size)
        batch = training_batch(processor, tokenizer, rows, root, device)
        output = model(**batch)
        loss = output.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad], 1.0)
        optimizer.step()
        optimizer.zero_grad()
        value = float(loss.detach())
        losses.append(value)
        window_losses.append(value)
        step += 1
        if step % log_every == 0:
            log(step)
    if step and step % log_every != 0:
        log(step)
    print(f"trained {step} steps, mean token loss {np.mean(losses[-50:]):.4f}", flush=True)

    final = evaluate(model, processor, tokenizer, val, root, device, args.eval_rows)
    print(f"FINAL_DISTANCE {json.dumps(final)}", flush=True)
    if final["mean_global"] is not None and final["mean_global"] < best_mean:
        best_mean, best_step, best_metrics = final["mean_global"], step, final
        model.save_pretrained(best_dir)
        (best_dir / "metrics.json").write_text(json.dumps({
            "step": step, "distance": final}, indent=1) + "\n")
    metrics = {"steps": step, "epochs": round(step / steps_per_epoch, 3),
               "batch_size": args.batch_size,
               "train_seconds": round(time.time() - started, 1),
               "mean_token_loss_last50": round(float(np.mean(losses[-50:])), 4),
               "baseline": baseline, "final": final,
               "best_step": best_step, "best": best_metrics,
               "history": history,
               "train_rows": len(train), "validation_rows": len(val),
               "validation_rows_total": len(val_all)}
    print("METRICS " + json.dumps(metrics), flush=True)
    if best_metrics is None:
        print("NO_IMPROVEMENT: no checkpoint beat the baseline; nothing pushed", flush=True)
        return
    (best_dir / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    (best_dir / "README.md").write_text(
        "# Visual Pointing LoRA\n\n"
        f"LoRA adapter trained on [styal/visual-pointing](https://huggingface.co/datasets/{args.dataset}) "
        f"for {best_step} steps.\n\n"
        f"Baseline mean pixel distance: {baseline['mean_global']} px.\n\n"
        f"Best mean pixel distance: {best_metrics['mean_global']} px.\n")
    token = os.environ.get("HF_TOKEN")
    if token:
        api = HfApi(token=token)
        api.create_repo(args.repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(repo_id=args.repo, repo_type="model", folder_path=best_dir,
                          commit_message="Add visual pointing LoRA and metrics")
        print(f"pushed {args.repo}", flush=True)


if __name__ == "__main__":
    main()
