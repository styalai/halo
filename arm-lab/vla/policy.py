"""Who answers the prompt: the real VLM, or a stand-in that speaks the same format.

Both take a picture plus a chat conversation and return text, streaming it token by
token through `on_token` so the page can show the reasoning while it is being written.
"""

from __future__ import annotations

import threading
from typing import Callable

Hooks = Callable[[str], None] | None


def adapter_base(path: str) -> tuple[str | None, str | None]:
    """(base model, adapter) when `path` is a LoRA adapter rather than a whole model.

    An adapter is a 136 MB file that needs the weights it was trained on; reading
    `adapter_config.json` is the only thing that says which release that is.
    """
    import json
    from pathlib import Path

    from huggingface_hub import hf_hub_download

    local = Path(path) / "adapter_config.json"
    try:
        file = local if local.exists() else Path(hf_hub_download(path, "adapter_config.json"))
    except Exception:
        return None, None
    return json.loads(file.read_text())["base_model_name_or_path"], path


class Scripted:
    """A fixed answer, for proving the loop without loading weights."""

    def __init__(self, text: str | None = None) -> None:
        self.text = text or (
            "Testing the loop: I go down onto the cube with the jaws open.\n"
            "[[0.05, -0.15, 0.065, 0.0, 0.6, 0.0]]"
        )

    def __call__(self, images, conversation, on_token: Hooks = None) -> str:
        if on_token is not None:
            for piece in self.text.split(" "):
                on_token(piece + " ")
        return self.text


class VlmPolicy:
    """A vision-language model in bf16, whichever family the path names.

    Loaded once and kept: the weights are 7.7 GB and a reload per decision would
    dominate everything else. Generation streams through a `TextIteratorStreamer`, so
    the caller sees the reasoning arrive rather than waiting for the whole answer.
    """

    def __init__(self, path: str, device: str = "mps", dtype: str = "bfloat16",
                 max_new_tokens: int = 160) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.device = device
        self.max_new_tokens = max_new_tokens
        base, self.adapter = adapter_base(path)
        try:
            self.processor = AutoProcessor.from_pretrained(base or path, fix_mistral_regex=True)
        except (TypeError, ValueError):
            # the flag is Mistral's; every other family rejects the kwarg
            self.processor = AutoProcessor.from_pretrained(base or path)
        self.tokenizer = self.processor.tokenizer
        # low_cpu_mem_usage matters on a small machine: the default loader materialises
        # the whole model in host RAM first, which restarts a Colab kernel when only a few
        # gigabytes are free. On CUDA the weights also go straight to the card.
        options = {"dtype": getattr(torch, dtype), "low_cpu_mem_usage": True}
        if str(device).startswith("cuda"):
            options["device_map"] = device
        model = AutoModelForImageTextToText.from_pretrained(base or path, **options)
        if "device_map" not in options:
            model = model.to(device)
        if self.adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter)
        self.model = model.eval()

    def __call__(self, images, conversation, on_token: Hooks = None,
                 max_new_tokens: int | None = None, do_sample: bool = False,
                 temperature: float = 0.9) -> str:
        from transformers import TextIteratorStreamer

        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=[text], images=list(images), return_tensors="pt").to(self.device)
        # `[THINK]` and `[/THINK]` are special tokens in the Ministral tokenizer, so
        # skip_special_tokens=True would drop the whole reasoning delimiter and leave
        # only its body. Keep special tokens and remove the template's own markers.
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=False)
        budget = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        options = dict(max_new_tokens=budget, do_sample=bool(do_sample), streamer=streamer)
        if do_sample:
            options["temperature"] = float(temperature)
        worker = threading.Thread(target=self.model.generate, kwargs=dict(
            **inputs, **options))
        worker.start()
        pieces = []
        for piece in streamer:
            pieces.append(piece)
            if on_token is not None:
                on_token(piece)
        worker.join()
        return self._clean("".join(pieces))

    def batch(self, items: list[tuple[list, list[dict]]],
              max_new_tokens: int | None = None, do_sample: bool = False,
              temperature: float = 0.9, top_p: float = 0.95) -> list[str]:
        """Generate one answer per (images, conversation) in a single forward per chunk.

        Decoder-only generation needs the prompts left-padded so every row ends at the
        same position and the generated tokens start at the same column. The model's own
        processor upscales the frames, so keep the chunk small enough for the GPU.
        """
        import torch

        budget = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        texts = [self.processor.apply_chat_template(conversation,
                                                    add_generation_prompt=True,
                                                    tokenize=False)
                 for _images, conversation in items]
        images = [list(images) for images, _conversation in items]
        original = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        try:
            inputs = self.processor(text=texts, images=images, return_tensors="pt",
                                    padding=True).to(self.device)
            options = dict(max_new_tokens=budget, do_sample=bool(do_sample))
            if do_sample:
                options.update(temperature=float(temperature), top_p=float(top_p))
            with torch.no_grad():
                output = self.model.generate(**inputs, **options)
        finally:
            self.tokenizer.padding_side = original
        prompt = int(inputs["input_ids"].shape[1])
        answers = []
        for row in output[:, prompt:]:
            answers.append(self._clean(self.tokenizer.decode(row,
                                                             skip_special_tokens=False)))
        return answers

    def _clean(self, text: str) -> str:
        for marker in ("<s>", "</s>", "<pad>", "[INST]", "[/INST]",
                       "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"):
            text = text.replace(marker, "")
        return text

    # --- one command, out of the alphabet ---------------------------------------------
    def alphabet(self):
        """The legal commands, built once from this model's tokenizer."""
        if getattr(self, "_alphabet", None) is None:
            from vla.actions import Alphabet

            self._alphabet = Alphabet(self.tokenizer)
        return self._alphabet

    def act(self, images, conversation, steps: int = 6) -> tuple[str | None, float, list]:
        """Pick a command instead of writing one: (text, probability, the decisions).

        No sampling, no free text, no parser. The prompt is read once per token the
        command needs, and every token is chosen from the continuations that keep the
        answer legal — so the model cannot answer with a sentence, a plan, or a direction
        that does not exist, and the probability it reports is the probability of the
        command, not of some phrasing of it.
        """
        import numpy as np
        import torch

        alphabet = self.alphabet()
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=[text], images=list(images), return_tensors="pt").to(self.device)
        node = alphabet.root
        picks = []
        probability = 1.0
        with torch.no_grad():
            for _ in range(steps):
                logits = self.model(**inputs).logits[0, -1]
                pick = alphabet.pick(logits, node)
                picks.append(pick)
                probability *= pick.probability
                if pick.done:
                    return pick.text, float(probability), picks
                node = node[pick.token]
                ids = torch.tensor([[pick.token]], device=inputs["input_ids"].device)
                inputs["input_ids"] = torch.cat([inputs["input_ids"], ids], dim=1)
                inputs["attention_mask"] = torch.cat(
                    [inputs["attention_mask"], torch.ones_like(ids)], dim=1)
        return None, 0.0, picks



# the old name, for the tools written before there was more than one family
Ministral = VlmPolicy
