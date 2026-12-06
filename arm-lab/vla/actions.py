"""The action alphabet: the only things the model is allowed to say.

A small model writing a sentence fails in ways a parser cannot repair — it writes
"forward" where it meant "move forward", it writes a plan paragraph instead of a command,
it invents a direction that does not exist. Instead of parsing an answer, mask the answer:
at each step only the tokens that continue a legal command keep their logits, and every
other token becomes impossible.

The alphabet is not a new vocabulary. It is the model's own tokens, already in the
embedding matrix, arranged into a trie:

    " move" -> " left"        two tokens, one command
    " grasp"                  one token, one command
    " turn" -> " pan_left"    two tokens, because "pan_left" is not a single token

That distinction costs nothing and buys a great deal: no embedding resize, no checkpoint
that has to remember it grew, and no token sitting in the matrix with a random vector the
model has no language prior for. The first token is the intent — move, turn, grip, grasp,
search, retreat — which is exactly the coarse decision worth measuring.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from vla.ego_text import parse

# The commands, as the model writes them. Primitives are single words because the
# controller, not the model, owns the sequence a primitive expands into.
TEXTS = (
    "move forward", "move back", "move left", "move right", "move up", "move down",
    "turn tilt_up", "turn tilt_down", "turn roll_cw", "turn roll_ccw",
    "turn pan_left", "turn pan_right",
    "grip open", "grip close",
    "grasp", "search", "retreat",
)

TERMINAL = None            # the key that marks a node as the end of a command
MAX_TOKENS = 6             # `turn roll_ccw` is five tokens in this tokenizer


@dataclass
class Pick:
    """One decision out of the alphabet: a token, and what it completes if anything."""

    token: int
    label: str
    text: str | None                      # the command, when this token completes one
    probability: float                    # over the legal continuations at this step
    ranked: list[tuple[str, float]] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return self.text is not None

    @property
    def command(self) -> dict | None:
        return parse(self.text) if self.text is not None else None


class Alphabet:
    """A trie over token ids, built from the model's own tokenizer.

    `root` maps token id -> node; a node is a dict of more tokens, and carries the
    terminal text under the `TERMINAL` key. Each command is encoded with a leading space,
    which is what the chat template leaves before the answer in this family. A command
    spelled without it would be a second spelling of the same intent, splitting the
    probability between two paths for no gain — and because the mask decides, not the
    model's preference, one spelling is enough.
    """

    def __init__(self, tokenizer, texts: tuple[str, ...] = TEXTS) -> None:
        self.tokenizer = tokenizer
        self.texts = texts
        self.root: dict = {}
        for text in texts:
            if parse(text) is None:
                raise ValueError(f"the parser does not accept {text!r}")
            for form in (" " + text,):
                ids = [int(i) for i in tokenizer.encode(form, add_special_tokens=False)]
                node = self.root
                for token in ids:
                    node = node.setdefault(token, {})
                if TERMINAL in node:
                    continue        # the two encodings collapse onto one path
                node[TERMINAL] = text

    # --- reading the trie ------------------------------------------------------------
    def children(self, node: dict) -> dict[int, str | None]:
        """token id -> the command it completes, or None when more tokens are needed."""
        found: dict[int, str | None] = {}
        for token, child in node.items():
            if token is TERMINAL:
                continue
            found[int(token)] = child.get(TERMINAL) if isinstance(child, dict) else None
        return found

    def words(self, node: dict | None = None) -> list[str]:
        """Every command still reachable from `node`."""
        node = self.root if node is None else node
        found = []
        for token, text in self.children(node).items():
            if text is not None:
                found.append(text)
            else:
                found.extend(self.words(node[token]))
        return sorted(set(found))

    def pick(self, logits, node: dict, top: int = 5) -> Pick:
        """Mask the logits to the legal continuations and take the largest.

        `logits` is the model's next-token scores in any numeric type; only the entries
        the trie allows are read. The probability is over the legal set, which is the
        question the model is actually being asked.
        """
        import numpy as np

        table = np.asarray(_dense(logits), dtype=np.float64)
        ids = list(self.children(node))
        scores = table[ids]
        shifted = scores - scores.max()
        weights = np.exp(shifted)
        total = float(weights.sum())
        order = np.argsort(-weights)
        ranked = [(self.label(ids[int(index)]), float(weights[int(index)] / total))
                  for index in order[:top]]
        token = int(ids[int(order[0])])
        return Pick(token=token, label=self.label(token),
                    text=self.children(node)[token],
                    probability=float(weights[int(order[0])] / total), ranked=ranked)

    def label(self, token: int) -> str:
        try:
            return self.tokenizer.decode([token]).strip()
        except Exception:                       # a token the decoder rejects is not fatal
            return f"<{token}>"


def _dense(logits):
    """A 1-D numeric array from a torch tensor, a list, or an array."""
    if hasattr(logits, "float"):                # torch
        return logits.float().cpu().numpy()
    return logits
