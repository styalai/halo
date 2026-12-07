#!/usr/bin/env python
"""`vision_lr`: the vision tower's parameters take their own rate, before the scheduler reads the groups.

A VLM adapter trained at one rate for its tower and its language layers hands the tower, whose gradient mass is
several times larger, the larger share of every globally clipped step. The split has to happen on the freshly built
optimizer, so a scheduler built afterwards records one base rate per group.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.optimizers.param_groups import regroup_vision_lr

BASE_LR = 5e-5
VISION_LR = 1e-5


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_tower = nn.Linear(4, 4)
        self.language_model = nn.Linear(4, 4)


def _optimizer(net: _Net) -> torch.optim.AdamW:
    decay = [p for n, p in net.named_parameters() if n.endswith("weight")]
    plain = [p for n, p in net.named_parameters() if not n.endswith("weight")]
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.1, "param_names": [n for n, _ in net.named_parameters()
                                                                 if n.endswith("weight")]},
            {"params": plain, "weight_decay": 0.0, "param_names": [n for n, _ in net.named_parameters()
                                                                  if not n.endswith("weight")]},
        ],
        lr=BASE_LR,
    )


def _groups_of(optimizer, net: _Net) -> dict[str, dict]:
    """Which group each parameter landed in, by its name in the model."""
    names = {id(p): n for n, p in net.named_parameters()}
    return {names[id(p)]: group for group in optimizer.param_groups for p in group["params"]}


def test_the_tower_takes_its_own_rate_and_the_language_layers_keep_the_run_rate():
    net = _Net()
    optimizer = _optimizer(net)
    moved = regroup_vision_lr(optimizer, net.named_parameters(), VISION_LR)
    groups = _groups_of(optimizer, net)

    assert moved == 2, "both tower parameters move, weight and bias"
    assert groups["vision_tower.weight"]["lr"] == VISION_LR
    assert groups["vision_tower.bias"]["lr"] == VISION_LR
    assert groups["language_model.weight"]["lr"] == BASE_LR
    assert groups["language_model.bias"]["lr"] == BASE_LR


def test_behaviour_outside_dtype_and_decay_is_carried_into_the_new_group():
    net = _Net()
    optimizer = _optimizer(net)
    regroup_vision_lr(optimizer, net.named_parameters(), VISION_LR)
    tower = [g for g in optimizer.param_groups if g["param_names"] == ["vision_tower.weight"]]

    assert len(tower) == 1
    assert tower[0]["weight_decay"] == 0.1, "the tower weight keeps its decay"
    assert tower[0]["lr"] == VISION_LR


def test_the_names_an_sr_optimizer_keys_noise_by_follow_their_parameters():
    net = _Net()
    optimizer = _optimizer(net)
    regroup_vision_lr(optimizer, net.named_parameters(), VISION_LR)
    for group in optimizer.param_groups:
        assert len(group["param_names"]) == len(group["params"])


def test_a_name_that_is_not_the_tower_leaves_every_group_untouched():
    net = _Net()
    optimizer = _optimizer(net)
    before = [dict(group) for group in optimizer.param_groups]
    moved = regroup_vision_lr(optimizer, net.named_parameters(), VISION_LR, marker="audio_tower")

    assert moved == 0
    assert [group["params"] for group in optimizer.param_groups] == [group["params"] for group in before]


def test_a_tensor_that_moved_updates_through_its_new_group():
    net = _Net()
    optimizer = _optimizer(net)
    regroup_vision_lr(optimizer, net.named_parameters(), VISION_LR)
    net.zero_grad()
    (net.vision_tower.weight.sum() + net.language_model.weight.sum()).backward()
    first = net.vision_tower.weight.detach().clone()
    optimizer.step()

    assert not torch.equal(net.vision_tower.weight, first), "the tower still trains"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
