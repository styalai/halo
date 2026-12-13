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

## What changed

Most robot-control models output motion — joint angles, metres, action tokens — which ties
them to one arm, one camera and one scene, and asks a lot of a small model. Armstral changes
the question: it is a fine-tune of Ministral 3 3B Reasoning that looks at one camera image and
answers one JSON object naming an action and a pixel (`{"action":"pick","object":[218,415]}`,
or a push with a second pixel for the direction). A geometric solver turns the pixel into a
position in 3D and moves the arm; the model never learns kinematics or the camera pose.

The solver: a one-time 16-point calibration moves the jaw tip through 16 poses and marks each
one in the image. The arm's own joint angles give the 3D, so every pose is a 2D–3D
correspondence. A direct linear transform over them gives the camera projection, RANSAC
rejects bad pointings, and the reprojection error is monitored. A pixel becomes a 3D ray, the
ray meets the bench, and the point becomes a joint solution. A new arm, bench or camera means
a new calibration, not a new model.

Training is three stages of Halo SFT on synthetic MuJoCo data with free labels, all public:
pointing (17,404 scenes, `styal/pointing-merged`), action choice (3,300 rows,
`styal/pointing-contract-thinking`), and the submitted multi-turn adapter (1,400 episodes,
`styal/Armstral-3B-pointing-multiturn`, LoRA rank 8) with continuation, failure-recovery and
`done` turns. A fourth stage, reinforcement learning for multi-task, did not beat stage 3 and
is not shipped. Everything that is not vision is geometry in `arm-lab/vla/` and
`arm-lab/tools/calib_lab.py`.

## Result

One command, one RTX 6000 PRO; 6 minutes with both models downloaded. Greedy decoding, so a
slice is a data replicate, not a seed. Pointing error is the mean pixel distance between the
named point and the true one; action-type accuracy is the fraction of rows where the action is
right.

| | base `Ministral-3-3B-Reasoning-2512` | **Armstral-3B** |
|---|---|---|
| Action named correctly | 0.0% | **100.0%** |
| Mean pixel error | 126.4 px | **12.5 px** |
| Slice 0 / 1 / 2, pixel error | 32.6 / 180.8 / 165.9 | 12.0 / 11.9 / 13.5 |
| Usable answers | 100% | 100% |

Closed loop in MuJoCo, from the model's own front camera: on the 92-task bench touch 15/16, go
16/16, push 34/44; on the 16-row pick bench **2/16 on the first turn and 6/16 with up to three
turns** (37.5%), each retry carrying the failure message and a freshly rendered frame. The full
retrain from the base reproduces the checkpoint: 100.0% action match and 12.2 px (12.0 / 12.1 /
12.4).

The base model names no action the contract accepts, so its match is zero on all three slices
and the point it writes is arbitrary; that is why its pixel error moves between runs (134.5 px
on an A10G, 126.4 px on the RTX 6000 PRO) while the checkpoint stays at 12.5 px. Teacher-forced
multi-turn, whole sequence right: 98.3% against 77.5% for the contract-thinking model it was
trained from. Training data (scene seeds 10000+) and eval data (seeds 20000+) share no scene,
episode or image.

## How to reproduce

The judged command is the eval of the shipped checkpoint:

```bash
python competition/eval.py --base mistralai/Ministral-3-3B-Reasoning-2512 \
    --model styal/Armstral-3B --limit 20 --slices 3 --device cuda
```

One GPU; no token, no installs, nothing uploaded. Measured on an RTX 6000 PRO in
**6 minutes**, downloads of both models included; 753 s on an A10G.

The training recipe is `competition/reproduce.sh`:

```bash
FULL=1 bash competition/reproduce.sh
```

It trains all three stages from the base model — pointing on `styal/pointing-merged`
(17,404 rows, 1,744 steps), action choice on `styal/pointing-contract-thinking`
(3,300 rows, 1,125 steps), multi-turn on `styal/Armstral-3B-pointing-multiturn`
(1,400 rows, 350 steps) — merges each, and scores the base and the final merge. Measured
on an RTX 6000 PRO: **6,235 s (1.7 hours)** — pointing 3,337 s, action choice 1,665 s,
multi-turn 780 s, merges 116 s, eval 337 s. The full retrain scores 100.0% action match
and **12.2 px** (12.0 / 12.1 / 12.4), against the shipped 12.5. The receipt is
`runs/reproduce/repro_receipt.json`.

Without `FULL=1` the same script runs only the submitted multi-turn stage from the public
stage-1 merge, in **20 minutes** (815 s training, 37 s merge, 322 s eval); that reproduced
merge scores 100.0% action match and 12.9 px (12.5 / 13.3 / 12.9 per slice), within 0.4 px
of the shipped 12.5.

The configs are `arm-lab/configs/halo-sft-v3-exact.yaml`,
`arm-lab/configs/halo-sft-contract-thinking.yaml` and
`arm-lab/configs/halo-sft-multiturn.yaml`: LoRA rank 8, 4,096-token sequences.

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
