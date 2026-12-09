"""HF Space: the SO-101 contract lab on ZeroGPU.

MuJoCo and the camera loop run in this process; the model runs in the ZeroGPU worker,
which only sees the frame and the state passed to `infer`. The answer is parsed here and
executed on the same arm the page shows.
"""

from __future__ import annotations

import os
import threading
import time
from io import BytesIO

os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np
import spaces
import gradio as gr
from PIL import Image

from tools.calib_lab import Lab
from vla.policy import VlmPolicy
from vla.primitives import messages, parse_primitive

SIZE = 640
MODEL_ID = "styal/pointing-halo-contract-thinking-merged"

LAB = Lab(seed=2, persist=True)
LAB.load()
LAB.set_mode("control")
LOCK = threading.Lock()


def _loop() -> None:
    last = time.perf_counter()
    while True:
        now = time.perf_counter()
        with LOCK:
            LAB.drain()
            LAB.step(now - last)
        last = now
        with LOCK:
            LAB.render()
        time.sleep(0.02)


threading.Thread(target=_loop, daemon=True, name="arm-loop").start()

POLICY = None


@spaces.GPU(duration=60)
def infer(image: Image.Image, joints, grip: float, roll: float, last: str,
          task: str) -> str:
    """One contract answer, on the GPU worker. The model is loaded on first use."""
    global POLICY
    if POLICY is None:
        POLICY = VlmPolicy(MODEL_ID, device="cuda", dtype="bfloat16",
                           max_new_tokens=192)
        POLICY.processor.image_processor.size = {"longest_edge": SIZE}
    conversation = messages(task, np.asarray(joints, dtype=float), float(grip),
                            float(roll), str(last), think=False)
    return POLICY([image], conversation)


def frame() -> Image.Image:
    with LOCK:
        return Image.open(BytesIO(LAB.frame)).convert("RGB")


def say(task: str):
    with LOCK:
        image = Image.open(BytesIO(LAB.frame)).convert("RGB")
        state = LAB.overlay()
    answer = infer(image, state["joints"], state.get("grip") or 0.0,
                   state.get("roll") or 0.0, state.get("message") or "", task)
    parsed = parse_primitive(answer)
    if parsed.usable:
        with LOCK:
            LAB.request({"primitive": parsed.primitive.as_object()})
        LAB.wait()
        time.sleep(0.2)
    with LOCK:
        message = LAB.message
    return frame(), answer.strip(), message


def reset_scene():
    with LOCK:
        LAB.request({"reset_scene": True})
    LAB.wait()
    return frame(), "scene reset"


with gr.Blocks(title="SO-101 contract lab") as demo:
    gr.Markdown("# SO-101 contract lab\nOne fixed camera, one action per turn, "
                "no calibration in the model: it names a pixel, the geometry acts.")
    with gr.Row():
        image = gr.Image(type="pil", label="arm camera", height=520)
        with gr.Column():
            task = gr.Textbox(value="pick the red cube", label="task")
            with gr.Row():
                ask = gr.Button("ask the model", variant="primary")
                reset = gr.Button("reset scene")
            answer = gr.Textbox(label="model answer", lines=8)
            message = gr.Textbox(label="result")
    ask.click(say, [task], [image, answer, message])
    reset.click(reset_scene, None, [image, message])
    timer = gr.Timer(1.0)
    timer.tick(frame, None, image)

demo.launch()
