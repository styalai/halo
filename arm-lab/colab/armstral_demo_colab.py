"""Armstral in Colab: drive the arm, on a free T4.

Everything is downloaded from public places; there is no token and nothing to install by
hand. Run it as a script (`colab run --gpu T4 colab/armstral_demo.py`) or paste the cells
of Armstral.ipynb one at a time.

What to expect on a T4: the model loads in float16 (Turing has no bf16) and a decision
takes tens of seconds, because it writes a think block and then one JSON action. This is a
demonstration, not real time.
"""

from __future__ import annotations

import os

# MuJoCo reads this at import time, so it has to be set first.
# EGL, not OSMesa: MuJoCo's software GL segfaults in the same process as a CUDA
# context, which is exactly what a Colab notebook has.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import urllib.request  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402

CODE_ZIP = "https://huggingface.co/spaces/styal/armstral/resolve/main/assets/arm-lab.zip"
MODEL = "styal/pointing-halo-contract-thinking-merged"
ROOT = Path("/content/arm-lab")
TASK = os.environ.get("ARMSTRAL_TASK", "push the red cube left")
SEED = int(os.environ.get("ARMSTRAL_SEED", "2"))
MAX_DECISIONS = 4


LOG = Path("/content/armstral.log")


def say(message: str) -> None:
    """Progress to a file as well as the cell: a kernel that dies takes the output with it."""
    import time

    line = f"{time.strftime('%H:%M:%S')} {message}"
    print(line, flush=True)
    try:
        with LOG.open("a") as handle:
            handle.write(line + "\n")
    except OSError:
        pass


def shell(command: str) -> None:
    subprocess.run(command, shell=True, check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def prepare() -> None:
    import importlib.util

    # find_spec, not import: importing MuJoCo initialises OSMesa, and doing that before
    # loading the model was enough to restart a 13 GB Colab kernel.
    have_mujoco = importlib.util.find_spec("mujoco") is not None
    say(f"mujoco installed already: {have_mujoco}")
    shell("apt-get -qq -y install libosmesa6 || sudo apt-get -qq -y install libosmesa6")
    say("libosmesa6 present")
    # --no-deps on purpose: Colab preinstalls torch, transformers and numpy, and replacing
    # any of them under a live kernel restarts it ("Kernel restarting before the code
    # finished"), which looks like a crash in our code and is not. mujoco-core is named
    # explicitly because --no-deps would otherwise skip it and leave a hollow package.
    if not have_mujoco:
        say("installing mujoco")
        # never reinstall a package the kernel has already imported: replacing its shared
        # library under a live process kills the kernel and looks like our bug
        shell("pip -q install --no-deps --force-reinstall mujoco==4.1.0 mujoco-core==4.1.0")
        say("mujoco installed")
    if not ROOT.exists():
        archive = Path("/content/arm-lab.zip")
        urllib.request.urlretrieve(CODE_ZIP, archive)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(ROOT)
    sys.path.insert(0, str(ROOT))
    # Python caches "this directory does not exist" for a path it failed to import
    # before, so a second run in the same kernel fails until the caches are dropped.
    import importlib

    importlib.invalidate_caches()
    sys.path_importer_cache.pop(str(ROOT), None)


def main() -> None:
    prepare()
    import numpy as np
    import torch

    from armlab.calib_lab import Lab
    from vla.policy import VlmPolicy
    from vla.primitives import messages, parse_primitive

    say("torch and the bundle are ready")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = "float16" if device == "cuda" else "float32"
    print(f"device {device}, dtype {dtype}")
    if device == "cuda":
        print("gpu", torch.cuda.get_device_name(0))

    started = time.perf_counter()
    say("loading the model")
    policy = VlmPolicy(MODEL, device=device, dtype=dtype, max_new_tokens=192)
    say(f"model loaded in {time.perf_counter() - started:.0f} s, "
        f"vram {torch.cuda.memory_allocated() / 1e9:.2f} GB" if device == "cuda"
        else f"model loaded in {time.perf_counter() - started:.0f} s")

    # The simulator goes second on purpose, including its import: importing
    # armlab.calib_lab initialises MuJoCo's OSMesa context, and doing that before the model
    # is on the card restarts a 13 GB Colab kernel.
    say("building the scene")
    from armlab.calib_lab import Lab
    lab = Lab(SEED, persist=True)
    if not lab.load():
        raise SystemExit("no camera in the bundle")
    lab.set_mode("control")
    lab.reset_scene()

    frames = []
    history = []
    first = True
    print(f"\ntask: {TASK}\n")
    for turn in range(MAX_DECISIONS):
        while not lab.settled(0.02):
            lab.step(0.02)
        joints = np.asarray(lab.q[:5], dtype=float)
        conversation = messages(TASK if first else "continue with the plan", joints,
                                lab.measured_grip(), float(lab.q[4]), lab.message,
                                think=False)
        if history:
            conversation = [conversation[0]] + history + conversation[1:]
        image = np.asarray(lab.scene.render(camera="front", size=640, axes=True)).copy()
        say(f"asking the model, turn {turn + 1}")
        began = time.perf_counter()
        answer = policy([image], conversation, max_new_tokens=192)
        took = time.perf_counter() - began
        parsed = parse_primitive(answer)
        print(f"--- turn {turn + 1} ({took:.0f} s) ---")
        print(answer.strip())
        frames.append(image)
        if not parsed.usable:
            print("unusable answer, stopping")
            break
        primitive = parsed.primitive.as_object()
        history += [
            {"role": "user", "content": [{"type": "text",
                                          "text": conversation[-1]["content"][-1]["text"]}]},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ]
        first = False
        if primitive["action"] == "done":
            print("plan complete")
            break
        lab.request({"primitive": primitive})
        started = time.perf_counter()
        while True:
            lab.drain()
            lab.step(0.02)
            if lab.settled(0.02) and not lab.queue and not lab.close_then:
                break
            if time.perf_counter() - started > 60:
                break
        print(f"result: {lab.message}")
        frames.append(np.asarray(lab.scene.render(camera="front", size=640,
                                                  axes=True)).copy())

    out = Path("/content/frames")
    out.mkdir(exist_ok=True)
    from PIL import Image

    for index, frame in enumerate(frames):
        Image.fromarray(frame).save(out / f"frame-{index:02d}.jpg", quality=88)
    print(f"\n{len(frames)} frames written to {out}")


if __name__ == "__main__":
    main()
