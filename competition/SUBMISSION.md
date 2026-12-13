# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-3B-Reasoning-2512
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: none
- Team lead: @styalai
- Branch of the public fork that holds the final code: armstral-3b
- Training and eval data: styal/Armstral-3B-pointing-multiturn (public)

## What changed and why

The model answers with pixels, never with a position in metres. One fixed camera watches
the bench; the model names the point it wants in that image (`{"action":"pick","object":[218,415]}`,
or a push with a second pixel for the direction); the arm's own motion estimates the camera
(projection matrix by direct linear transform over six or more posed pointings, RANSAC
against bad ones, re-estimated when the reprojection error rises); the pixel becomes a 3D
ray and the ray becomes a joint solution. Nothing about the camera is stored in the weights,
so the same checkpoint survives a camera that is moved, and there is no calibration step for
a person to do. Training is three stages of Halo SFT, all on synthetic MuJoCo data with
free labels: a pointing adapter on 17,404 scenes (`styal/pointing-merged`) puts the jaw-tip
pixel on the object; a contract-thinking adapter on 3,300 contract rows
(`styal/pointing-contract-thinking`) teaches a short `[THINK]` block and the primitive
grammar; the submitted multi-turn adapter (1,400 episodes,
`styal/Armstral-3B-pointing-multiturn`, LoRA rank 8, one epoch) adds continuation,
failure-recovery and `done` turns. The submitted training starts from the public
contract-thinking merge `styal/pointing-halo-contract-thinking-merged`.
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

The judged command, on the public Halo image. It downloads the eval from the public
dataset first, so the same command runs on the base commit as well as on the submission:

```bash
bash -c "python -c \"from huggingface_hub import hf_hub_download; import shutil; \
shutil.copy(hf_hub_download('styal/Armstral-3B-pointing-multiturn','reproduce/eval.py',\
repo_type='dataset'),'/tmp/eval.py')\" && python /tmp/eval.py \
  --base mistralai/Ministral-3-3B-Reasoning-2512 --model styal/Armstral-3B \
  --limit 20 --slices 3 --device cuda"
```

One GPU; measured on an RTX 6000 PRO in 6 minutes, downloads of both models included, and
on an A10G (24 GB) in 753 s. No token, no installs, nothing uploaded.

Training, from the public stage-1 model and the public data:

```bash
hf download styal/pointing-halo-contract-thinking-merged --local-dir /tmp/merged
hf download styal/Armstral-3B-pointing-multiturn --repo-type dataset --local-dir /data
halo launch sft arm-lab/configs/halo-sft-multiturn.yaml -- --max_steps=350 --report_to=none
```

The config is `arm-lab/configs/halo-sft-multiturn.yaml`: LoRA rank 8, effective batch 8,
350 steps, 4,096-token sequences, two epochs of the 1,400-row set.

## Platforms used

Hugging Face — all the GPU work, about 45 hours (training, the evaluation and the
closed-loop bench), plus the model, the datasets and this writeup's Space. MuJoCo 4.1.0 —
the simulator. Nothing ran on a partner platform.

## What it builds on

None beyond Halo, the base model `mistralai/Ministral-3-3B-Reasoning-2512`, the SO-101 arm
model from LeRobot, and MuJoCo 4.1.0.

## Limits

The eval measures where the model points and which primitive it names, not whether the arm
finishes a task. The closed-loop pick bench in MuJoCo is the honest second number: on 16
pick rows the model holds the cube **2 times on the first turn** and **6 times when it may
retry from the failure message and a freshly rendered frame**, up to three turns (37.5%).
The pick aims the closing midpoint and closes to 0.815 (28 mm), one millimetre of squeeze
per side on a 30 mm cube. The remaining failures are the model pointing at the box on some
retries, and the jaws not closing on a face at the blue and yellow positions even at a 1 px
aim. An earlier version of this controller pinned the cube to the fingertips whenever a
close looked close, which made a miss render as a grasp, and the pick numbers and clips
before 2026-12-12 come from that. They are withdrawn. The model does not see what it
holds: two frames of the same pose, one with a cube between the jaws and one without, get
the same answer, so holding would be controller state rather than something the model
knows. Compound instructions were not made reliable and are not claimed. Everything was
measured in MuJoCo; the transfer to a physical SO-101 is argued from the geometry, not
demonstrated. One consequence worth stating: the multi-turn training data's success and
failure turns were generated by the controller that pinned the cube, so some of them
describe a grasp the simulator did not perform. The pointing labels — the task this eval
scores — are pixel labels and are unaffected.

## Acknowledgment

- Rules read and accepted by: @styalai, 2026-12-05
