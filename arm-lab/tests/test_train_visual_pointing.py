"""The batch builder masks every prompt token and keeps every answer token."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from tools.train_visual_pointing import (  # noqa: E402
    SYSTEM, batch_rows, filter_rows, training_batch,
)


class StubTokenizer:
    eos_token = "\u0001"
    pad_token = "\u0000"
    padding_side = "right"


class StubProcessor:
    tokenizer = StubTokenizer()

    def __init__(self):
        self.sizes = []

    def apply_chat_template(self, conversation, add_generation_prompt=True, tokenize=False):
        system = conversation[0]["content"][0]["text"]
        task = conversation[1]["content"][1]["text"]
        return f"<image>{system}|{task}|"

    def __call__(self, text, images, return_tensors=None, padding=None):
        self.sizes.append([image.size for image in images])
        rows = [[ord(char) for char in item] for item in text]
        width = max(len(row) for row in rows)
        ids = np.full((len(rows), width), ord(self.tokenizer.pad_token), dtype=np.int64)
        mask = np.zeros((len(rows), width), dtype=np.int64)
        for index, row in enumerate(rows):
            ids[index, : len(row)] = row
            mask[index, : len(row)] = 1
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}


def rows_for(root: Path, targets, sizes=None):
    rows = []
    for index, target in enumerate(targets):
        name = f"image-{index}.png"
        size = (sizes or {}).get(index, (4, 4))
        Image.new("RGB", size, (index * 10, 0, 0)).save(root / name)
        rows.append({"image": name, "instruction": f"task {index}", "target": target,
                     "system": SYSTEM})
    return rows


def test_batch_masks_every_prompt_token(tmp_path):
    processor = StubProcessor()
    rows = rows_for(tmp_path, ['{"point":[1,2]}', '{"col":3,"row":4}'])
    batch = training_batch(processor, processor.tokenizer, rows, tmp_path, "cpu")
    labels = batch["labels"]
    ids = batch["input_ids"]
    for index, row in enumerate(rows):
        prompt = processor.apply_chat_template(
            [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
             {"role": "user", "content": [{"type": "image"},
                                          {"type": "text", "text": "Task: " + row["instruction"]}]}])
        assert (labels[index, : len(prompt)] == -100).all()
        answer = ids[index, len(prompt): len(prompt) + len(row["target"])]
        assert answer.tolist() == [ord(char) for char in row["target"]]
    assert (labels[batch["attention_mask"] == 0] == -100).all()


def test_batch_keeps_rows_independent(tmp_path):
    processor = StubProcessor()
    rows = rows_for(tmp_path, ['{"pixel":[9,9]}', '{"u":1,"v":2}'])
    batch = training_batch(processor, processor.tokenizer, rows, tmp_path, "cpu")
    assert batch["input_ids"].shape[0] == 2
    assert (batch["attention_mask"].sum(dim=1) > 0).all()


def test_batch_gives_every_image_the_same_size(tmp_path):
    processor = StubProcessor()
    rows = rows_for(tmp_path, ['{"point":[1,2]}', "It is left of the gripper."],
                    sizes={0: (640, 640), 1: (336, 336)})
    training_batch(processor, processor.tokenizer, rows, tmp_path, "cpu")
    assert processor.sizes[0] == [(640, 640), (640, 640)]


def row(shape="point", crop=None, describe=False):
    item = {"answer_key": shape, "point": [1, 2]}
    if crop:
        item["crop_size"] = crop
    if describe:
        item.pop("point")
        item.pop("answer_key")
    return item


def test_a_second_epoch_keeps_going():
    train = [{"index": index} for index in range(10)]
    first = batch_rows(train, 0, 4)
    last = batch_rows(train, 2, 4)
    wrapped = batch_rows(train, 3, 4)
    assert [row["index"] for row in first] == [0, 1, 2, 3]
    assert [row["index"] for row in last] == [8, 9, 0, 1]
    assert [row["index"] for row in wrapped] == [2, 3, 4, 5]
    assert all(len(batch_rows(train, step, 4)) == 4 for step in range(25))


def test_filters_narrow_the_rows():
    train = [row("point"), row("pixel"), row(crop=320), row("col"), row("col", crop=320),
             row(describe=True)]
    val = [row("point"), row("pixel"), row(crop=320)]
    keep, scored = filter_rows(train, val, only_shape="point")
    assert len(keep) == 2
    assert len(scored) == 2

    keep, scored = filter_rows(train, val, drop_describe=True)
    assert len(keep) == 5
    assert len(scored) == 3

    keep, scored = filter_rows(train, val, only_full=True)
    assert len(keep) == 4
    assert len(scored) == 2

    keep, scored = filter_rows(train, val, only_shape="col", only_full=True)
    assert len(keep) == 1
    assert scored == []
