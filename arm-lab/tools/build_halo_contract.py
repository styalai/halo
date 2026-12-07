"""The contract rows in the shape Halo's SFT reads.

`styal/pointing-contract-pointing` carries `image` (a relative path), `system`,
`instruction` and `target`, the shape this project's own trainer reads. Halo wants a
`messages` column, and it reads a column literally named `image` as a second image source
and expands the pixels twice, so the conversation alone goes into `halo/`.

    ./.venv/bin/python tools/build_halo_contract.py

The image paths are written with the mount prefix, because Halo's dataloader workers do
not run in the dataset directory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "styal/pointing-contract-pointing"
OUT = Path(__file__).resolve().parents[1] / "data" / "contract-halo"
MOUNT = os.environ.get("POINTING_MOUNT", "/data")


def halo_rows(rows: list[dict]) -> list[dict]:
    built = []
    for row in rows:
        image = f"{MOUNT}/{row['image']}"
        built.append({"messages": [
            {"role": "system", "content": [{"type": "text", "text": row["system"]}]},
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "Task: " + row["instruction"]}]},
            {"role": "assistant", "content": [{"type": "text", "text": row["target"]}]},
        ]})
    return built


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    for split in ("train", "validation"):
        source = hf_hub_download(REPO, f"{split}.jsonl", repo_type="dataset")
        rows = [json.loads(line) for line in Path(source).read_text().splitlines()]
        built = halo_rows(rows)
        path = OUT / f"{split}.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in built) + "\n")
        api.upload_file(path_or_fileobj=str(path), path_in_repo=f"halo/{split}.jsonl",
                        repo_id=REPO, repo_type="dataset",
                        commit_message="Add the conversation-only Halo split")
        print(f"{split}: {len(built)} rows -> {REPO}/halo/{split}.jsonl")


if __name__ == "__main__":
    main()
