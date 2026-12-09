"""GRPO on the contract policy: sample K answers per prompt, execute them, learn from the
measured result.

    python tools/grpo_contract.py --data /data --prompts 8 --steps 4 --smoke

The rollout runs eight in-process MuJoCo benches in parallel; sampling and the log-prob
forward run on the GPU. Halo's own GRPO trainers refuse image inputs, so this loop is
ours; the SFT stage that produced the init model is Halo's.

Reward, per completion:

    valid JSON                        +0.2   (-0.5 unparsable)
    action matches the instruction    +0.3   (a wrong action caps the episode here)
    measured gate passes              +1.0   touch <=28 mm, pick <=12 mm and 30-90% closed,
                                            push moved >=10 mm and off <=10 mm, go reached
    proximity                          +0.3 * exp(-miss / 15 mm)
    think block present on a first turn +0.1

"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from tools.fast_rollout import Rollout
from vla.policy import VlmPolicy
from vla.primitives import parse_primitive

SIZE = 640
DT = 0.0125              # validated against the lab; 0.05 changes pick outcomes
# Language only: the vision tower stays exactly at SFT, so a changed encoder cannot
# pull the scene description away from the image.
LORA_TARGETS = (r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                r"|mlp\.(gate_proj|up_proj|down_proj))")


# --- rollouts in parallel ------------------------------------------------------------------

def _rollout_worker(jobs, results) -> None:
    bench = Rollout(seed=2, dt=DT)
    while True:
        job = jobs.get()
        if job is None:
            break
        ident, seed, primitive = job
        try:
            bench.reset(int(seed))
            result = bench.run(primitive)
        except Exception as problem:            # report, never kill the pool
            result = {"action": primitive.get("action"), "error": str(problem),
                      "ok": False, "message": f"error: {problem}"}
        results.put((ident, result))


class RolloutPool:
    def __init__(self, workers: int = 8) -> None:
        # Spawn, never fork: the parent has the VLM on CUDA by now, and a forked child
        # inherits that context and hangs before its first MuJoCo step.
        context = mp.get_context("spawn")
        self.jobs = context.Queue()
        self.results = context.Queue()
        self.procs = [context.Process(target=_rollout_worker,
                                      args=(self.jobs, self.results),
                                      daemon=True) for _ in range(workers)]
        for proc in self.procs:
            proc.start()

    def submit(self, jobs: list[tuple[str, int, dict]]) -> list[str]:
        ids = []
        for ident, seed, primitive in jobs:
            self.jobs.put((ident, seed, primitive))
            ids.append(ident)
        return ids

    def collect(self, ids: list[str]) -> dict[str, dict]:
        out = {}
        while len(out) < len(ids):
            ident, result = self.results.get()
            out[ident] = result
        return out

    def close(self) -> None:
        for _ in self.procs:
            self.jobs.put(None)
        for proc in self.procs:
            proc.join(timeout=5)


# --- the reward ----------------------------------------------------------------------------

def reward(primitive, result: dict, wanted: str, answer: str) -> float:
    """One point for a complete pass; a small distance signal for a correct-action miss.

    A pure pass/fail reward left every group at the same score — six passes or six
    failures — so no step had variance and nothing trained. The miss term keeps the
    pass at 1.0 and pays at most 0.25, only when the action is the one the instruction
    asked for; a wrong action or an unparsable answer still earns zero.
    """
    if primitive is None or primitive["action"] != wanted:
        return 0.0
    action = primitive["action"]
    if action == "go":
        return 0.0 if "short of that point" in str(result.get("message", "")) else 1.0
    near = result.get("contact_mm")
    if action == "touch":
        if near is not None and near <= 28.0:
            return 1.0
        return 0.25 * float(np.exp(-near / 15.0)) if near is not None else 0.0
    if action == "pick":
        closed = result.get("closed_pct")
        if near is not None and near <= 12.0 and closed is not None and 30.0 <= closed < 90.0:
            return 1.0
        return 0.25 * float(np.exp(-near / 15.0)) if near is not None else 0.0
    if action == "push":
        moved = result.get("push_moved_mm")
        off = result.get("push_off_mm")
        if moved is not None and moved >= 10.0 and (off is None or off <= 10.0):
            return 1.0
        return 0.25 * float(np.exp(-off / 15.0)) if off is not None else 0.0
    return 0.0


# --- log-probability of an answer under the policy -----------------------------------------

def answer_logprob(policy, image: Image.Image, conversation: list[dict],
                   answer: str) -> torch.Tensor:
    model = policy.model
    processor = policy.processor
    prompt_text = processor.apply_chat_template(conversation, add_generation_prompt=True,
                                                tokenize=False)
    prompt = processor(text=[prompt_text], images=[image], return_tensors="pt")
    answer_ids = policy.tokenizer(answer, add_special_tokens=False,
                                  return_tensors="pt")["input_ids"]
    input_ids = torch.cat([prompt["input_ids"], answer_ids], dim=1).to(policy.device)
    attention = torch.ones_like(input_ids)
    extra = {key: value.to(policy.device) for key, value in prompt.items()
             if key not in ("input_ids", "attention_mask")}
    outputs = model(input_ids=input_ids, attention_mask=attention, **extra)
    logits = outputs.logits.float()
    prompt_len = int(prompt["input_ids"].shape[1])
    answer_logits = logits[:, prompt_len - 1:-1]
    logprobs = torch.log_softmax(answer_logits, dim=-1)
    picked = logprobs.gather(-1, answer_ids.to(policy.device).unsqueeze(-1)).squeeze(-1)
    # Mean per token, not the sum: a 200-token answer summed gave grad norms in the
    # thousands and made the clip, not the advantage, set the step size.
    return picked.mean()


# --- training ------------------------------------------------------------------------------

def load_prompts(data: Path, count: int, seed: int, actions: tuple[str, ...]) -> list[dict]:
    rows = [json.loads(line) for line in (data / "train.jsonl").read_text().splitlines()]
    chosen = []
    for row in rows:
        if len(row["messages"]) != 3:
            continue
        parsed = parse_primitive(row["messages"][2]["content"][0]["text"])
        if parsed.usable and parsed.primitive.action in actions:
            chosen.append(row)
    random.Random(seed).shuffle(chosen)
    return chosen[:count]


def prompt_parts(row: dict, data: Path) -> tuple[Image.Image, list[dict]]:
    messages = row["messages"]
    image_path = next(part["image"] for part in messages[1]["content"]
                      if part["type"] == "image")
    image = Image.open(str(image_path).replace("/data", str(data)))
    conversation = [messages[0], {"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": next(part["text"] for part in messages[1]["content"]
                                      if part["type"] == "text")},
    ]}]
    return image, conversation


def sample_answers(policy, image: Image.Image, conversation: list[dict], k: int,
                   chunk: int) -> list[str]:
    answers: list[str] = []
    for start in range(0, k, max(1, chunk)):
        rows = min(max(1, chunk), k - start)
        answers.extend(policy.batch([([image], conversation)] * rows, do_sample=True,
                                    temperature=1.3, top_p=0.95, max_new_tokens=192))
    return answers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="styal/pointing-halo-contract-thinking-merged")
    parser.add_argument("--data", default=str(Path(__file__).resolve().parents[1] / "data"
                                              / "pointing-contract-thinking"))
    parser.add_argument("--prompts", type=int, default=8)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--sample-chunk", type=int, default=8,
                        help="rows per sampling forward; K is split into chunks of this")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--actions", default="pick,push,touch",
                        help="label actions to train on; go is left out because it always passes")
    parser.add_argument("--out", default="/tmp/grpo-contract")
    parser.add_argument("--smoke", action="store_true",
                        help="one prompt, one optimisation step, print every reward")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.smoke:
        args.prompts, args.steps = 1, 1

    data = Path(args.data)
    actions = tuple(part.strip() for part in args.actions.split(",") if part.strip())
    prompts = load_prompts(data, args.prompts, args.seed, actions)
    print(f"{len(prompts)} prompts, {args.steps} steps, k={args.k}, actions {actions}",
          flush=True)

    policy = VlmPolicy(args.model, device=args.device, max_new_tokens=256)
    policy.processor.image_processor.size = {"longest_edge": SIZE}
    from peft import LoraConfig, get_peft_model

    policy.model = get_peft_model(policy.model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, target_modules=LORA_TARGETS,
        task_type="CAUSAL_LM"))
    policy.model.train()
    trainable = [param for param in policy.model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    print(f"trainable tensors {len(trainable)}", flush=True)

    pool = RolloutPool(args.workers)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        per_step = max(1, len(prompts) // max(1, args.steps))
        plan = [prompts[index * per_step:(index + 1) * per_step]
                for index in range(args.steps)]
        plan = [part for part in plan if part]
        prepared = [prompt_parts(row, data) for row in plan[0]]
        answers = [sample_answers(policy, image, conversation, args.k, args.sample_chunk)
                   for image, conversation in prepared]
        for step, step_rows in enumerate(plan):
            step_prepared, step_answers = prepared, answers
            jobs = []
            for pidx, answer_list in enumerate(step_answers):
                for kidx, answer in enumerate(answer_list):
                    parsed = parse_primitive(answer)
                    if parsed.usable:
                        jobs.append((f"{step}:{pidx}:{kidx}", step_rows[pidx]["seed"],
                                     parsed.primitive.as_object()))
            ids = pool.submit(jobs)
            # GPU work for the next step runs while these rollouts execute on the CPUs.
            if step + 1 < len(plan):
                prepared = [prompt_parts(row, data) for row in plan[step + 1]]
                answers = [sample_answers(policy, image, conversation, args.k,
                                          args.sample_chunk)
                           for image, conversation in prepared]
            else:
                prepared, answers = [], []
            results = pool.collect(ids)
            loss_total, updates, all_rewards, grad_norm = 0.0, 0, [], None
            optimizer.zero_grad()
            for pidx, ((image, conversation), answer_list) in enumerate(
                    zip(step_prepared, step_answers)):
                primitives = []
                for answer in answer_list:
                    parsed = parse_primitive(answer)
                    primitives.append(parsed.primitive.as_object() if parsed.usable else None)
                label = parse_primitive(
                    step_rows[pidx]["messages"][2]["content"][0]["text"]).primitive.action
                rewards = [reward(primitives[kidx],
                                  results.get(f"{step}:{pidx}:{kidx}", {}),
                                  label, answer)
                           for kidx, answer in enumerate(answer_list)]
                all_rewards.extend(rewards)
                mean = float(np.mean(rewards))
                std = float(np.std(rewards)) or 1.0
                advantages = [(value - mean) / std for value in rewards]
                for answer, advantage in zip(answer_list, advantages):
                    if abs(advantage) < 1e-9:
                        continue
                    logprob = answer_logprob(policy, image, conversation, answer)
                    (-advantage * logprob).backward()
                    loss_total += float(-advantage * logprob)
                    updates += 1
            if updates:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
                optimizer.step()
                optimizer.zero_grad()
            if (step + 1) % 10 == 0:
                policy.model.save_pretrained(out / f"step-{step + 1}")
                print("sample", step_answers[0][0][:220], flush=True)
            print(f"step {step + 1}/{len(plan)} "
                  f"loss {loss_total / max(1, updates):.4f} "
                  f"reward {np.mean(all_rewards):.3f} grad {grad_norm} "
                  f"task {step_rows[0]['messages'][1]['content'][-1]['text'].splitlines()[0]}",
                  flush=True)
        policy.model.save_pretrained(out / "final")
    finally:
        pool.close()
    print(f"done in {time.perf_counter() - started:.0f} s, adapter in {out}", flush=True)


if __name__ == "__main__":
    main()
