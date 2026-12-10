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
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.multiturn_format import (DONE, LATER, actions_of, feedback, image_of,
                                    plain_copy, reword_task, task_of, text_of)


def with_recovery_and_done(source: dict, variant: int) -> dict:
    """Copy one teacher episode, injecting at most one failed action before completion.

    Every assistant turn must parse. A label the contract refuses (a pixel that rounds to
    640, say) would leave fewer actions than turns, and the retry injection would index
    past the end — the crash that cost a full build. It is refused here instead.
    """
    source = json.loads(json.dumps(source))
    row = {"seed": int(source["seed"]), "messages": source["messages"][:3]}
    original = source["messages"][3:]
    actions = actions_of(source)
    # actions_of reads the whole row, and the first decision (index 2) is not in `original`
    turns = sum(1 for message in original if message["role"] == "assistant")
    if len(actions) != 1 + turns:
        raise ValueError(f"episode {source.get('seed')} has {1 + turns} turns but "
                         f"{len(actions)} readable actions")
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
    seen = 1                      # skip the first decision, which is already in the row
    for message in original:
        if message["role"] == "user":
            row["messages"].append(message)
            continue
        action = actions[seen]
        seen += 1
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
    row["task"] = task_of(row)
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
        row["task"] = task_of(row)
        row["episode"] = f"replay-{row['seed']}-{index}"
        row["recovery"] = "replay"
        row["goals"] = actions_of(row)
        copy_images(row, data, out)
        kept[index] = row
    return kept


PUSH_CLAUSE = (", then push", ", and after that push", "; next, push")


def relational_pair(triple: dict) -> dict | None:
    """Cut a pick→place→push episode down to pick→place, dropping the push clause.

    The compound row is built as [pick, place, push]; its first five messages are already
    a complete relational placement, but the instruction still asks for the push. Keeping
    that text would teach the model to stop in the middle of its own plan.
    """
    messages = triple["messages"]
    if len(messages) < 5:
        return None
    row = {"seed": triple["seed"], "messages": json.loads(json.dumps(messages[:5]))}
    for part in row["messages"][1]["content"]:
        if part["type"] != "text":
            continue
        head, _, rest = part["text"].partition("\n")
        for clause in PUSH_CLAUSE:
            if clause in head:
                head = head.split(clause, 1)[0]
                break
        part["text"] = f"{head}\n{rest}"
    # The think block and the action JSON share one part, so cut the plan line only:
    # splitting the whole part at " Then push" would delete the action with it.
    think_part = row["messages"][2]["content"][0]
    lines = think_part["text"].split("\n")
    for index, line in enumerate(lines):
        if line.startswith("plan:") and " Then push the " in line:
            lines[index] = line.split(" Then push the ", 1)[0]
    think_part["text"] = "\n".join(lines)
    return row


def candidates(seed: int, images: str, mount: str) -> dict:
    """What one scene can teach: a box placement, a relational one, and a push episode.

    The simulator import is lazy so this module stays importable in the GPU eval job.
    """
    from tools.build_contract_thinking import rows_for_scene

    produced = rows_for_scene(seed, Path(images), mount)
    finished = [row for row in produced if row["messages"][-1]["role"] == "assistant"]
    pair = [row for row in finished if len(row["messages"]) == 5]
    triple = [row for row in finished if len(row["messages"]) >= 7]
    # A scene with only two props already yields a relational pair; it just has no push
    # to cut, so it arrives as a five-message row whose instruction never says "box".
    box_rows = [row for row in pair if "box" in task_of(row)]
    short_rel = [row for row in pair if "box" not in task_of(row)]
    rel = relational_pair(triple[0]) if triple else (short_rel[0] if short_rel else None)
    return {"seed": seed, "box": box_rows[0] if box_rows else None,
            "rel": rel, "triple": triple[0] if triple else None}


# Relational placement is the worst action and the rarest in the first set, so it is half
# the mix. Box placement and push each keep a quarter.
ORDER = ("rel", "box", "rel", "triple")


def _choose(found: dict, index: int, pushes: int,
            push_budget: int | None) -> tuple[str | None, dict | None]:
    for shift in range(len(ORDER)):
        kind = ORDER[(index + shift) % len(ORDER)]
        row = found.get(kind)
        if row is None:
            continue
        if kind == "triple" and push_budget is not None and pushes >= push_budget:
            continue
        return kind, row
    return None, None


def generate(out: Path, start_seed: int, count: int, variant_offset: int = 0,
             push_budget: int | None = None, workers: int = 1) -> list[dict]:
    """Pick episodes per scene, spending the push budget before falling back to pairs.

    The push cap is a property of the mix, not of the scenes: most scenes can teach a
    push, so choosing the longest episode every time put 62% of the rows over the limit.
    """
    rows: list[dict] = []
    pushes = 0
    skipped = 0
    seed = start_seed
    attempts = 0
    while len(rows) < count and attempts < count * 40:
        found = candidates(seed, str(out / "images"), "/data")
        kind, chosen = _choose(found, len(rows) + variant_offset, pushes, push_budget)
        if chosen is not None:
            try:
                row = with_recovery_and_done(chosen, len(rows) + variant_offset)
            except ValueError:
                skipped += 1            # one broken scene must not end a two hour build
            else:
                row["kind"] = kind
                rows.append(row)
                pushes += int("push" in actions_of(row))
        seed += 1
        attempts += 1
        if attempts % 25 == 0:
            print(f"{len(rows)}/{count} episodes, {pushes} push, seed {seed}", flush=True)
    if skipped:
        print(f"skipped {skipped} scenes with an unreadable label", flush=True)
    if skipped > max(3, int(0.05 * count)):
        raise RuntimeError(f"{skipped} of {skipped + len(rows)} scenes had a broken label")
    if len(rows) != count:
        raise RuntimeError(f"only generated {len(rows)} of {count} episodes")
    return rows


def generate_parallel(out: Path, start_seed: int, count: int, variant_offset: int = 0,
                      push_budget: int | None = None, workers: int = 8) -> list[dict]:
    """Same selection, with scene building spread over worker processes.

    Selection stays in the parent and consumes seeds in order, so the result does not
    depend on which worker finished first.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    images = str(out / "images")
    seeds = iter(range(start_seed, start_seed + count * 40))
    rows: list[dict] = []
    pushes = 0
    skipped = 0
    pending: dict[int, object] = {}
    executor = ProcessPoolExecutor(max_workers=workers,
                                   mp_context=multiprocessing.get_context("spawn"))
    try:
        def submit() -> bool:
            for candidate in seeds:
                pending[candidate] = executor.submit(candidates, candidate, images, "/data")
                return True
            return False

        for _ in range(workers * 3):
            if not submit():
                break
        while pending and len(rows) < count:
            seed = min(pending)
            found = pending.pop(seed).result()
            submit()
            kind, chosen = _choose(found, len(rows) + variant_offset, pushes, push_budget)
            if chosen is not None:
                try:
                    row = with_recovery_and_done(chosen, len(rows) + variant_offset)
                except ValueError:
                    skipped += 1        # one broken scene must not end a two hour build
                    row = None
                if row is not None:
                    row["kind"] = kind
                    rows.append(row)
                    pushes += int("push" in actions_of(row))
                if len(rows) % 25 == 0:
                    print(f"{len(rows)}/{count} episodes, {pushes} push, seed {seed}",
                          flush=True)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    if skipped:
        print(f"skipped {skipped} scenes with an unreadable label", flush=True)
    if skipped > max(3, int(0.05 * count)):
        raise RuntimeError(f"{skipped} of {skipped + len(rows)} scenes had a broken label")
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
        if "[THINK]" not in text_of(answers[0]):
            raise ValueError("the first decision has no think block")
        if any("[THINK]" in text_of(message) for message in answers[1:]):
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
        "kind": dict(Counter(row.get("kind", "replay") for row in train)),
        "turns": dict(Counter(len(actions_of(row)) for row in train)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--replay-data", default="")
    parser.add_argument("--train-episodes", type=int, default=1600)
    parser.add_argument("--validation-episodes", type=int, default=150)
    parser.add_argument("--replay-rows", type=int, default=400)
    parser.add_argument("--train-seed", type=int, default=10000)
    parser.add_argument("--validation-seed", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=0,
                        help="scene builders in parallel; 0 uses the available CPUs")
    args = parser.parse_args()
    if args.workers <= 0:
        args.workers = max(1, min(8, os.cpu_count() or 1))
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    replay: list[dict] = []
    if args.replay_data and args.replay_rows:
        replay = replay_rows(Path(args.replay_data), out, args.replay_rows, 17)
    # Spend the push budget so the finished mix stays under 40% once replay rows land.
    total = args.train_episodes + len(replay)
    replay_push = sum("push" in actions_of(row) for row in replay)
    push_budget = max(0, int(round(0.36 * total)) - replay_push)
    print(f"push budget {push_budget} episodes, {replay_push} replay pushes, "
          f"{total} rows", flush=True)
    if args.workers > 1:
        train = generate_parallel(out, args.train_seed, args.train_episodes,
                                  push_budget=push_budget, workers=args.workers)
    else:
        train = generate(out, args.train_seed, args.train_episodes,
                         push_budget=push_budget)
    validation = generate_parallel(out, args.validation_seed, args.validation_episodes,
                                   variant_offset=2, push_budget=None,
                                   workers=max(1, args.workers))
    train.extend(replay)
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
