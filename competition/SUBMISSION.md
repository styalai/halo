# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-3B-Reasoning-2512
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: none
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: <!-- branch -->

## What changed and why

The model answers with pixels, never with a position in metres. One fixed camera watches
the bench; the model names the point it wants in that image (`{"action":"pick","object":[218,415]}`,
or a push with a second pixel for the direction); the arm's own motion estimates the camera
(projection matrix by direct linear transform over six or more posed pointings, RANSAC
against bad ones, re-estimated when the reprojection error rises); the pixel becomes a 3D
ray and the ray becomes a joint solution. Nothing about the camera is stored in the weights,
so the same checkpoint survives a camera that is moved, and there is no calibration step for
a person to do. Training is two stages of Halo SFT on 1,400 scripted MuJoCo episodes with
free labels: a contract-thinking adapter that teaches a short `[THINK]` block on the first
turn and the primitive grammar, then the submitted multi-turn adapter (LoRA rank 8, one
epoch) trained on the same episodes with continuation, failure-recovery and `done` turns.
Everything that is not vision is geometry in `arm-lab/vla/` and `arm-lab/tools/calib_lab.py`.

## Result

Held-out pointing task, three independent 20-row slices of the 120-row validation split,
one command, one RTX 6000 PRO. Greedy decoding, so a slice is a data replicate, not a seed.

| | base `Ministral-3-3B-Reasoning-2512` | **Armstral-3B** |
|---|---|---|
| Action named correctly | 0.0% | **100.0%** |
| Mean pixel error | 126.4 px | **12.5 px** |
| Slice 0 / 1 / 2, pixel error | 32.6 / 180.8 / 165.9 | 12.0 / 11.9 / 13.5 |
| Usable answers | 100% | 100% |

The base model is fluent about the scene and names no action the contract accepts, so its
action match is zero on all three slices; its pixel error is the distance between the point
it happens to write and the true one, which is why it moves between runs (134.5 px on an
A10G, 126.4 px on the RTX 6000 PRO) while the checkpoint's mean stays at 12.5 px. Training
data (scene seeds 10000+) and eval data (seeds 20000+) share no scene, episode or image.

## How to reproduce

```bash
python competition/eval.py --base mistralai/Ministral-3-3B-Reasoning-2512 \
    --model styal/Armstral-3B --limit 20 --slices 3 --device cuda
```

One GPU, any with 16 GB or more; measured on an RTX 6000 PRO in 6 minutes, downloads of
both models included. No token, no installs, nothing uploaded; it prints both models and the
per-slice table.

## What it builds on

<!-- builds_on -->

## Limits

The eval measures where the model points and which primitive it names, not whether the arm
finishes a task. The closed-loop bench in MuJoCo is the honest second number, and it is
weaker: <!-- bench sentence -->. Grasping is the ceiling, because the jaws must arrive within a few millimetres of
a cube whose point was guessed from one image. The model does not see what it holds: two
frames of the same pose, one with a cube between the jaws and one without, get the same
answer, so holding is controller state, not something the model knows. Compound
instructions were not made reliable and are not claimed. Everything was measured in MuJoCo;
the transfer to a physical SO-101 is argued from the geometry, not demonstrated.

## Acknowledgment

- Rules read and accepted by: @styalai, 2026-12-05
