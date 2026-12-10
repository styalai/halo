"""Upload a trained folder without tripping Hugging Face's model-card validation.

Halo writes a card whose `base_model` is the local training path (`/tmp/merged`). The Hub
refuses that: `base_model` must be a repo id. Rather than fight the card, stage the
weights, upload them without a README, then write a card that names the real base repo.
"""

from __future__ import annotations

import shutil
from pathlib import Path

PATTERNS = ("*.safetensors", "*.bin", "*.json", "*.model", "*.txt", "*.jinja",
            "*.py", "*.tiktoken", "*.md")

CARD = """---
base_model: {base}
library_name: {library}
tags:
- robotics
- vision-language-action
- so101
- white-circle-halo-competition
---

# {title}

{description}

Trained with Halo for the White Circle Halo Competition. Synthetic MuJoCo renders of a
SO-101 arm. The model answers with one JSON primitive per turn and points at a pixel; it
never writes metres, joint angles or trajectories.
"""


def stage(folder: str | Path, staging: str | Path) -> Path:
    """Copy the weights and config, but never the generated README."""
    source, target = Path(folder), Path(staging)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    copied = []
    for pattern in PATTERNS:
        for file in sorted(source.glob(pattern)):
            if file.name == "README.md":
                continue
            shutil.copyfile(file, target / file.name)
            copied.append(file.name)
    if not copied:
        raise RuntimeError(f"nothing to upload in {source}")
    if not any(name.endswith((".safetensors", ".bin")) for name in copied):
        raise RuntimeError(f"no weights in {source}")
    return target


def upload_model_folder(api, repo: str, folder: str | Path, base: str,
                        title: str, description: str, private: bool = True,
                        library: str = "peft") -> list[str]:
    """Stage, upload, then publish a card that names a real base repo."""
    staging = Path("/tmp/hf-upload") / repo.replace("/", "__")
    staged = stage(folder, staging)
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(staged),
                      commit_message=f"{title}: weights and config")
    api.upload_file(path_or_fileobj=CARD.format(base=base, library=library, title=title,
                                                description=description).encode(),
                    path_in_repo="README.md", repo_id=repo, repo_type="model",
                    commit_message=f"{title}: model card")
    files = api.list_repo_files(repo, repo_type="model")
    if "README.md" not in files or not any(name.endswith(".safetensors") for name in files):
        raise RuntimeError(f"{repo} is missing weights or its card: {files}")
    return files
