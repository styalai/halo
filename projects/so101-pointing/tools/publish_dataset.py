"""Push the recordings to a private HuggingFace dataset.

    ./.venv/bin/python tools/publish_dataset.py --repo styal/so101-demos --dry-run
    ./.venv/bin/python tools/publish_dataset.py --repo styal/so101-demos

Private until the submission, which requires it public with a card naming the
competition — the rules for an `ft-*` track are explicit about that. Uploading is three
pieces: the episode folders as they were recorded, `rows.jsonl` rebuilt with paths
relative to this dataset, and the card.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.build_dataset import episode_row

CARD = """---
license: apache-2.0
task_categories:
  - robotics
tags:
  - so101
  - vision-language-action
  - manipulation
  - mujoco
---

# SO-101 pick and place

A vision-language policy learning to pick a named cube off a table and put it in a box.
The demonstrations come from a scripted expert in MuJoCo: it is told where the cube and
the box are, so it produces clean moves, and the task is to learn to produce the same
moves **from a picture alone**.

Recorded for the White Circle Halo Competition. Private for now; it becomes public before
the submission.

## What is in it

```
episodes/0000/turns.jsonl      one line per turn: state, thought, action, what happened
episodes/0000/images/00k.jpg   the frames, 320x320
episodes/0000/meta.json        task, colour, seed, success, whether it misses first
rows.jsonl                     the same episodes as conversations, ready to train
```

Each episode is one conversation. A turn is the picture **before** the move and the one
**after** it, the measured state, then a sentence saying what changed and one JSON action.

```
Picture 1 is before your last move, picture 2 after it.
Task: put the red cube in the box
Joints (rad): [+0.009, -0.559, +0.572, +1.559, -0.128]
Grip: 0.00   (jaws open)  (0 = open, 1 = shut)
Roll (rad): -0.128
Last command: home
---
The episode starts. The red cube is right of the jaws, about 13 cm before them.
{"x": 0.14, "y": 0.201, "z": 0.07, "grip": 0.65, "roll": -0.128}
```

## The action

Five numbers in the arm's own frame, metres, origin at the base:

| field | meaning |
|---|---|
| `x` | right of the arm |
| `y` | away from the arm across the table |
| `z` | up; the point is **between the fingertips**, so a cube on the table is gripped at `z = 0.01` |
| `grip` | 0 open, 1 shut |
| `roll` | the jaws turned about the tool axis, radians |

There is no duration: the controller moves at a fixed joint speed. Reachable band with
the gripper vertical: `x -0.27..0.26`, `y -0.16..0.31`, `z 0.005..0.09`.

## The episodes

200 recorded: 147 clean (8 turns) and 53 that miss a grasp first and recover (11 turns).
The miss turns are deliberate — the gripper measures its own closing, so a turn can say
`Grip: 1.00 (jaws shut, empty)` and the next sentence has to admit the miss.

50 episodes per cube colour. Every recorded episode ends with the cube in the box.

## Provenance

The scene, the arm and its meshes are `lerobot/so101-tabletop-mujoco` (Apache-2.0), from
MuJoCo Menagerie's `robotstudio_so101`. The moves are produced by our own IK and
controller; the frames are rendered by MuJoCo. The recordings themselves are ours and are
released under Apache-2.0.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--staging", default="data/hf")
    parser.add_argument("--repo", default="styal/so101-demos")
    parser.add_argument("--dry-run", action="store_true", help="stage and report, upload nothing")
    args = parser.parse_args()

    raw, staging = ROOT / args.raw, ROOT / args.staging
    staging.mkdir(parents=True, exist_ok=True)

    folders = sorted(folder for folder in raw.iterdir() if (folder / "turns.jsonl").exists())
    rows = [episode_row(folder, prefix="episodes/") for folder in folders]
    rows = [row for row in rows if row["success"]]
    (staging / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (staging / "README.md").write_text(CARD)

    turns = sum(row["turns"] for row in rows)
    pictures = sum(len(row["images"]) for row in rows)
    print(f"staged {len(rows)} conversations, {turns} turns, {pictures} pictures")
    print(f"  episodes: {len(folders)} folders from {raw.relative_to(ROOT)}")
    print(f"  rows.jsonl: {(staging / 'rows.jsonl').stat().st_size / 1e3:.0f} KB")
    if args.dry_run:
        print("dry run: nothing uploaded")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    who = api.whoami()
    print(f"uploading as {who['name']} to {args.repo} (private)")
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(raw), path_in_repo="episodes", repo_id=args.repo,
                      repo_type="dataset", commit_message="episodes")
    for name in ("rows.jsonl", "README.md"):
        api.upload_file(path_or_fileobj=str(staging / name), path_in_repo=name,
                        repo_id=args.repo, repo_type="dataset",
                        commit_message=f"add {name}")
    files = api.list_repo_files(args.repo, repo_type="dataset")
    print(f"done: https://huggingface.co/datasets/{args.repo}")
    print(f"  {len(files)} files on the hub, {len([f for f in files if f.endswith('.jpg')])} pictures")


if __name__ == "__main__":
    main()
