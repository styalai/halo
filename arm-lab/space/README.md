---
title: Pointing Halo Contract Lab
emoji: 🤖
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
short_description: SO-101 contract lab with a 3B vision model
models:
  - styal/pointing-halo-contract-thinking-merged
---

# Pointing Halo Contract Lab

The SO-101 lab: one 640 px camera frame, a task, and one action per turn. The model
names a pixel and an action; the geometry turns the pixel into a grasp, a touch, a
hover or a push. MuJoCo runs on the Space CPU, the 3B model on ZeroGPU.

Aim point: the fixed, non-moving jaw tip. The model sees only the picture; there is no
camera calibration in the weights and no depth sensor.
