"""The alphabet is a trie of the model's own tokens: it cannot emit anything else."""

from __future__ import annotations

import numpy as np
import pytest

from vla.actions import TEXTS, Alphabet
from vla.ego_text import parse


class FakeTokenizer:
    """One token per word, so the trie's shape is what the test is about."""

    def __init__(self) -> None:
        words = set()
        for text in TEXTS:
            words.update(text.split())
        words.update({"move", "turn", "grip"})
        self.ids = {word: index + 5 for index, word in enumerate(sorted(words))}
        self.words = {index: word for word, index in self.ids.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.ids[word] for word in text.split()]

    def decode(self, ids) -> str:
        return " ".join(self.words[int(i)] for i in ids)


def test_every_promised_command_is_in_the_alphabet():
    alphabet = Alphabet(FakeTokenizer())
    assert sorted(alphabet.words()) == sorted(TEXTS)
    for text in TEXTS:
        assert parse(text) is not None, text


def test_the_first_token_is_the_intent():
    alphabet = Alphabet(FakeTokenizer())
    tokenizer = alphabet.tokenizer
    roots = alphabet.children(alphabet.root)
    firsts = {tokenizer.words[token]: text for token, text in roots.items()}
    assert set(firsts) == {"move", "turn", "grip", "grasp", "search", "retreat"}
    # the primitives are the whole command; the others need a second token
    assert firsts["grasp"] == "grasp" and firsts["search"] == "search"
    assert firsts["move"] is None and firsts["turn"] is None and firsts["grip"] is None


def test_pick_ignores_a_token_outside_the_alphabet():
    """A huge score on a word the model is not allowed to say must not win."""
    tokenizer = FakeTokenizer()
    alphabet = Alphabet(tokenizer)
    logits = np.zeros(len(tokenizer.ids) + 10)
    logits[0] = 1e6                        # a forbidden token, by far the largest
    logits[tokenizer.ids["search"]] = 5.0  # the largest *legal* one
    pick = alphabet.pick(logits, alphabet.root)
    assert pick.token == tokenizer.ids["search"]
    assert pick.probability > 0.9


def test_a_second_token_completes_the_command():
    tokenizer = FakeTokenizer()
    alphabet = Alphabet(tokenizer)
    move = next(token for token, text in alphabet.children(alphabet.root).items()
                if tokenizer.words[token] == "move")
    node = alphabet.root[move]
    logits = np.zeros(len(tokenizer.ids) + 10)
    logits[tokenizer.ids["left"]] = 10.0
    pick = alphabet.pick(logits, node)
    assert pick.done and pick.text == "move left"
    assert pick.command == {"command": "move", "direction": "left", "size": "small"}


def test_primitives_parse_as_themselves():
    assert parse("grasp") == {"command": "grasp"}
    assert parse("search") == {"command": "search"}
    assert parse("retreat") == {"command": "retreat"}


def test_an_alphabet_the_parser_rejects_is_refused():
    class Broken(FakeTokenizer):
        def encode(self, text: str, add_special_tokens: bool = False):
            return super().encode(text)

    with pytest.raises(ValueError):
        Alphabet(FakeTokenizer(), texts=("move sideways",))
