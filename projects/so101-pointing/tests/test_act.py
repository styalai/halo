"""`act` picks a command out of the alphabet, one masked token at a time."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vla.actions import TEXTS
from vla.policy import VlmPolicy


class Batch(dict):
    def to(self, device):
        return self


class Processor:
    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer

    def apply_chat_template(self, conversation, add_generation_prompt=True, tokenize=False):
        return "prompt"

    def __call__(self, text, images, return_tensors="pt"):
        return Batch(input_ids=torch.tensor([[1, 2, 3]]),
                     attention_mask=torch.ones((1, 3), dtype=torch.long))


class Model:
    """Scores whatever token ids the test names, at the last position."""

    def __init__(self, tokenizer, wanted: list[str]) -> None:
        self.tokenizer = tokenizer
        self.wanted = wanted
        self.calls = 0

    def __call__(self, **inputs):
        sequence = inputs["input_ids"]
        # how many tokens have been appended so far
        step = min(sequence.shape[1] - 3, len(self.wanted) - 1)
        scores = torch.full((1, sequence.shape[1], self.tokenizer.vocab_size), -10.0)
        target = self.wanted[step]
        scores[0, -1, self.tokenizer.ids[target]] = 10.0
        self.calls += 1
        return type("Out", (), {"logits": scores})()


class Tokenizer:
    """Every word is one token, spelled with the leading space the template leaves."""

    def __init__(self) -> None:
        words = sorted({" " + word for text in TEXTS for word in text.split()})
        self.ids = {word: index + 5 for index, word in enumerate(words)}
        self.words = {index: word for word, index in self.ids.items()}
        self.vocab_size = len(self.ids) + 10

    def encode(self, text, add_special_tokens=False):
        return [self.ids[" " + word] for word in text.split()]

    def decode(self, ids):
        return "".join(self.words.get(int(i), "?") for i in ids)


def policy_for(wanted: list[str]):
    tokenizer = Tokenizer()
    policy = VlmPolicy.__new__(VlmPolicy)
    policy.tokenizer = tokenizer
    policy.processor = Processor(tokenizer)
    policy.model = Model(tokenizer, wanted)
    policy.device = "cpu"
    policy._alphabet = None
    return policy, tokenizer


def test_a_one_token_command_is_one_forward_pass():
    tokenizer = Tokenizer()
    policy, _ = policy_for([" grasp"])
    text, probability, picks = policy.act([None], [])
    assert text == "grasp"
    assert probability > 0.99
    assert len(picks) == 1
    assert policy.model.calls == 1


def test_a_two_token_command_walks_the_trie():
    tokenizer = Tokenizer()
    policy, _ = policy_for([" move", " left"])
    text, probability, picks = policy.act([None], [])
    assert text == "move left"
    assert [pick.label for pick in picks] == ["move", "left"]
    assert 0.0 < probability <= 1.0


def test_an_illegal_first_token_is_never_taken():
    """The model scores 'grasp' and 'search' alike for a move; only moves are legal here."""
    tokenizer = Tokenizer()
    policy, _ = policy_for([" move", " up"])
    text, _, picks = policy.act([None], [])
    assert text == "move up"
    assert picks[0].token in policy.alphabet().children(policy.alphabet().root)


def test_the_probability_is_over_the_legal_set():
    policy, tokenizer = policy_for([" grasp"])
    _, probability, picks = policy.act([None], [])
    ranked = dict(picks[0].ranked)
    assert abs(sum(ranked.values()) - 1.0) < 0.05
    assert ranked["grasp"] == pytest.approx(picks[0].probability, abs=0.01)
