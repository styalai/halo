"""Build multi-goal conversations with continuation, recovery and completion turns.

The scene geometry and action pixels come from the contract generator. This builder keeps
only its pick/place and pick/place/push episodes, then adds measured-style feedback after
an injected failure and a final `done` decision. A failure repeats the current goal; it
never advances the plan. Later user turns do not say which subgoal comes next.

    python tools/build_multiturn.py --out /output --replay-data /replay \
        --train-episodes 1000 --validation-episodes 120 --replay-rows 400

The raw rows name images under /data. `halo/` contains the same rows with images embedded
for Halo's VLM loader. New train and validation seeds are disjoint from the old dataset.
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.build_contract_thinking import rows_for_scene
from vla.primitives import parse_primitive

DONE = {"role": "assistant", "content": [{"type": "text", "text": '{"action":"done"}'}]}
LATER = ("continue with the plan", "keep going", "do the next step", "finish the plan")
WORDINGS = (
    ("put the ", "place the "),
    ("put the ", "move the "),
    (", then push ", ", and after that push "),
    (", then push ", "; next, push "),
)


def image_of(message: dict) -> str | None:
    return next((part["image"] for part in message["content"]
                 if part.get("type") == "image"), None)


def assistant_text(message: dict) -> str:
    return next(part["text"] for part in message["content"] if part["type"] == "text")


def actions_of(row: dict) -> list[str]:
    actions = []
    for message in row["messages"]:
        if message["role"] != "assistant":
            continue
        parsed = parse_primitive(assistant_text(message))
        if parsed.usable:
            actions.append(parsed.primitive.action)
    return actions


def plain_copy(message: dict) -> dict:
    parsed = parse_primitive(assistant_text(message))
    if not parsed.usable:
        raise ValueError("cannot repeat an unusable assistant action")
    text = json.dumps(parsed.primitive.as_object(), separators=(",", ":"))
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def feedback(previous_user: dict, last: str, wording: str, image: bool = False) -> dict:
    """Execution feedback only: no remaining-plan or next-subgoal hint."""
    old = next(part["text"] for part in previous_user["content"] if part["type"] == "text")
    state = old.split("\n", 1)[1] if "\n" in old else old
    state = state.split("Last command:", 1)[0].rstrip()
    content = []
    path = image_of(previous_user)
    if image and path is not None:
        content.append({"type": "image", "image": path})
    content.append({"type": "text", "text": (
        f"Task: {wording}\n{state}\nLast command: {last}")})
    return {"role": "user", "content": content}


def reword_task(row: dict, variant: int) -> None:
    message = row["messages"][1]
    for part in message["content"]:
        if part["type"] != "text":
            continue
        head, rest = part["text"].split("\n", 1)
        task = head.removeprefix("Task: ")
        old, new = WORDINGS[variant % len(WORDINGS)]
        if old in task:
            task = task.replace(old, new, 1)
        part["text"] = f"Task: {task}\n{rest}"


def with_recovery_and_done(source: dict, variant: int) -> dict:
    """Copy one teacher episode, injecting at most one failed action before completion."""
    source = json.loads(json.dumps(source))
    row = {"seed": int(source["seed"]), "messages": source["messages"][:3]}
    original = source["messages"][3:]
    actions = actions_of(source)
    recovery = ("pick", "place", "push")[variant % 3] if variant % 8 < 3 else "none"
    if recovery not in actions:
        recovery = "none"
    injected = False
    if recovery == "pick":
        last = ("pick failed; no object is held; retry the current goal "
                "without advancing the plan")
        row["messages"].append(feedback(row["messages"][1], last, LATER[variant % 4]))
        row["messages"].append(plain_copy(row["messages"][2]))
        injected = True
    for position, message in enumerate(original):
        if message["role"] == "user":
            row["messages"].append(message)
            continue
        action = actions[(position + 1) // 2]
        row["messages"].append(message)
        if action == recovery and not injected:
            # The repeated answer is deliberate: the failed subgoal is still current.
            last = (f"{action} failed; the {action} goal is not complete; "
                    "retry the current goal without advancing the plan")
            previous_user = row["messages"][-2]
            row["messages"].append(feedback(previous_user, last, LATER[variant % 4]))
            row["messages"].append(plain_copy(message))
            injected = True
    last_user = next(message for message in reversed(row["messages"])
                     if message["role"] == "user")
    row["messages"].append(feedback(
        last_user, "all requested goals succeeded; reply done", LATER[(variant + 1) % 4]))
    row["messages"].append(json.loads(json.dumps(DONE)))
    for message in row["messages"]:
        if message["role"] != "user":
            continue
        for part in message["content"]:
            if part["type"] == "text" and "jaws open" in part["text"]:
                part["text"] = part["text"].replace("Jaw closure: 100% closed",
                                                    "Jaw closure: 0% closed")
    reword_task(row, variant)
    row["task"] = next(part["text"] for part in row["messages"][1]["content"]
                       if part["type"] == "text").splitlines()[0].removeprefix("Task: ")
    row["episode"] = f"{row['seed']}-{variant}"
    row["recovery"] = recovery
    row["goals"] = actions + ["done"]
    return row


def copy_images(row: dict, source: Path, target: Path) -> None:
    for message in row["messages"]:
        path = image_of(message)
        if path is None:
            continue
        name = Path(path).name
        destination = target / "images" / name
        if not destination.exists():
            shutil.copyfile(source / "images" / name, destination)


def embedded(row: dict, root: Path) -> dict:
    messages = []
    for message in row["messages"]:
        content = []
        for part in message["content"]:
            if part.get("type") != "image":
                content.append(part)
                continue
            path = root / "images" / Path(part["image"]).name
            payload = base64.b64encode(path.read_bytes()).decode("ascii")
            content.append({"type": "image", "image": f"data:image/jpeg;base64,{payload}"})
        messages.append({"role": message["role"], "content": content})
    return {"messages": messages, "task": row["task"], "episode": row["episode"]}


def write_split(rows: list[dict], out: Path, name: str) -> None:
    with (out / f"{name}.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    halo = out / "halo"
    halo.mkdir(exist_ok=True)
    with (halo / f"{name}.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(embedded(row, out), separators=(",", ":")) + "\n")


def replay_rows(data: Path, out: Path, count: int, seed: int) -> list[dict]:
    rows = [json.loads(line) for line in (data / "train.jsonl").read_text().splitlines()]
    rows = [row for row in rows if len(row["messages"]) == 3]
    random.Random(seed).shuffle(rows)
    kept = rows[:count]
    for index, row in enumerate(kept):
        row = json.loads(json.dumps(row))
        row["task"] = next(part["text"] for part in row["messages"][1]["content"]
                           if part["type"] == "text").splitlines()[0].removeprefix("Task: ")
        row["episode"] = f"replay-{row['seed']}-{index}"
        row["recovery"] = "replay"
        row["goals"] = actions_of(row)
        copy_images(row, data, out)
        kept[index] = row
    return kept


def generate(out: Path, start_seed: int, count: int, variant_offset: int = 0) -> list[dict]:
    rows = []
    seed = start_seed
    attempts = 0
    while len(rows) < count and attempts < count * 30:
        produced = rows_for_scene(seed, out / "images", "/data")
        compound = [row for row in produced if len(row["messages"]) >= 5
                    and row["messages"][-1]["role"] == "assistant"]
        if compound:
            row = max(compound, key=lambda item: len(item["messages"]))
            rows.append(with_recovery_and_done(row, len(rows) + variant_offset))
        seed += 1
        attempts += 1
        if attempts % 10 == 0:
            print(f"{len(rows)}/{count} episodes, seed {seed}", flush=True)
    if len(rows) != count:
        raise RuntimeError(f"only generated {len(rows)} of {count} episodes")
    return rows


def validate(train: list[dict], validation: list[dict]) -> dict:
    train_seeds = {row["seed"] for row in train}
    validation_seeds = {row["seed"] for row in validation}
    if train_seeds & validation_seeds:
        raise ValueError("train and validation share scene seeds")
    for row in train + validation:
        roles = [message["role"] for message in row["messages"]]
        if roles[0] != "system" or roles[1:] != ["user", "assistant"] * ((len(roles) - 1) // 2):
            raise ValueError("messages do not alternate user and assistant")
        answers = [message for message in row["messages"] if message["role"] == "assistant"]
        if "[THINK]" not in assistant_text(answers[0]):
            raise ValueError("the first decision has no think block")
        if any("[THINK]" in assistant_text(message) for message in answers[1:]):
            raise ValueError("a later decision repeats the think block")
        if len(row["messages"]) > 3 and actions_of(row)[-1] != "done":
            raise ValueError("a multi-goal episode has no completion decision")
        for message in row["messages"]:
            path = image_of(message)
            if path is not None and not Path(path).name:
                raise ValueError("invalid image path")
    push_rows = sum("push" in actions_of(row) for row in train)
    push_pct = 100.0 * push_rows / len(train)
    if push_pct > 40.0:
        raise ValueError(f"push rows exceed 40%: {push_pct:.1f}%")
    return {
        "train_rows": len(train),
        "validation_rows": len(validation),
        "train_seeds": len(train_seeds),
        "validation_seeds": len(validation_seeds),
        "seed_overlap": 0,
        "push_rows": push_rows,
        "push_pct": round(push_pct, 1),
        "recovery": dict(Counter(row.get("recovery", "replay") for row in train)),
        "turns": dict(Counter(len(actions_of(row)) for row in train)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--replay-data", default="")
    parser.add_argument("--train-episodes", type=int, default=1000)
    parser.add_argument("--validation-episodes", type=int, default=120)
    parser.add_argument("--replay-rows", type=int, default=400)
    parser.add_argument("--train-seed", type=int, default=10000)
    parser.add_argument("--validation-seed", type=int, default=20000)
    args = parser.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    train = generate(out, args.train_seed, args.train_episodes)
    validation = generate(out, args.validation_seed, args.validation_episodes,
                          variant_offset=2)
    if args.replay_data and args.replay_rows:
        train.extend(replay_rows(Path(args.replay_data), out, args.replay_rows, 17))
    random.Random(23).shuffle(train)
    summary = validate(train, validation)
    write_split(train, out, "train")
    write_split(validation, out, "validation")
    (out / "dataset.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "README.md").write_text(
        "# SO-101 multi-turn contract episodes\n\n"
        "Synthetic MuJoCo scenes for the White Circle Halo Competition. Each multi-goal "
        "conversation starts with one think block, continues with JSON-only actions, "
        "includes measured-style success or failure feedback, and ends with `done`. "
        "Failure examples retry the current goal rather than advancing the plan. "
        "Train and validation scenes use disjoint seeds.\n\n"
        "```json\n" + json.dumps(summary, indent=2) + "\n```\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
