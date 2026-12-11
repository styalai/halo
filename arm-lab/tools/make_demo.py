"""Record a run of the model driving the arm, as a video the writeup can show.

Two views side by side: the bench camera the model actually sees, and a top view, so the
3D layout is legible. Every frame is rendered while the episode runs, so the video is the
simulation, not a re-enactment.

    python tools/make_demo.py --task "pick the red cube" --out /out/pick.mp4

Prints the transcript: the first-turn think block, then the JSON of each decision, and why
the run stopped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from tools.calib_lab import FAST_TOKENS, MAX_DECISIONS, Lab
from vla.policy import VlmPolicy
from vla.primitives import messages, parse_primitive

SIZE = 480
VIEWS = ("front", "top")
FPS = 12
EVERY = 5            # render one frame every five control steps


GOAL_CUE = "all requested goals succeeded; reply done"


def goal_met(lab: Lab, task: str) -> bool:
    """Whether the task's own end state holds, checked the way the bench checks it.

    The model was trained to answer `done` after reading this very sentence, and the demo
    never said it, so no run could ever finish. The check is real: the object is in the
    box, or the jaws are holding it, not a hint about what to do next.
    """
    lowered = task.lower()
    if "push" in lowered:
        # a push is done when the object actually travelled: the controller measured it
        return lab.push_moved is not None and lab.push_moved >= 10.0
    if "box" in lowered:
        return lab.scene.cubes_in_box() > 0
    return lab.held is not None


def frame_of(lab: Lab) -> np.ndarray:
    views = [np.asarray(lab.scene.render(camera=name, size=SIZE, axes=True)).copy()
             for name in VIEWS]
    return np.concatenate(views, axis=1)


def pump(lab: Lab, frames: list, limit: float = 30.0) -> None:
    """Run the command to completion, recording frames on the way."""
    before = lab.message
    started = time.perf_counter()
    step = 0
    while True:
        lab.drain()
        lab.step(0.02)
        step += 1
        if step % EVERY == 0:
            frames.append(frame_of(lab))
        if lab.settled(0.02) and not lab.queue and not lab.close_then and lab.message != before:
            break
        if time.perf_counter() - started > limit:
            break
    for _ in range(8):                     # let the result settle into the picture
        lab.drain()
        lab.step(0.02)
        frames.append(frame_of(lab))


SEARCH = ((0, 0),)          # one shot: the search cost five times the time and
                            # cannot bridge a miss the model made 13-78 mm wide


def run_primitive(lab: Lab, primitive: dict, frames: list,
                  search: bool = False) -> dict:
    """Execute a primitive, with the same local search the bench's controller uses.

    `act_best` retries a missed grasp at four neighbours: a 3B model cannot see a distance
    change and steer, the geometry can. The demo used to run the raw pixel once, which made
    it several times harsher than the bench it is being compared with.
    """
    pixel = primitive["object"]
    last = None
    offsets = ((0, 0), (18, 0), (-18, 0), (0, 18), (0, -18)) if search else SEARCH
    for du, dv in offsets:
        u, v = int(round(pixel[0])) + du, int(round(pixel[1])) + dv
        if not (0 <= u < SIZE and 0 <= v < SIZE):
            continue
        moved = dict(primitive)
        moved["object"] = [u, v]
        lab.request({"primitive": moved})
        pump(lab, frames)
        last = dict(lab.message and {"message": lab.message} or {})
        if primitive["action"] != "pick" or lab.held is not None:
            return {"pixel": [u, v], "offset": [du, dv], "message": lab.message,
                    "held": lab.held is not None}
    return {"pixel": list(pixel), "offset": None,
            "message": lab.message, "held": lab.held is not None}


def write_video(frames: list, path: Path, fps: int = FPS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio_ffmpeg
    except ModuleNotFoundError:
        # no mp4 encoder here: a GIF always works, and losing a finished run to a missing
        # package is worse than a larger file
        from PIL import Image
        gif = path.with_suffix(".gif")
        small = [Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2))
                 for f in frames]
        small[0].save(gif, save_all=True, append_images=small[1:],
                      duration=int(1000 / fps), loop=0, optimize=True)
        return gif
    writer = imageio_ffmpeg.write_frames(
        str(path), (frames[0].shape[1], frames[0].shape[0]),
        pix_fmt_in="rgb24", pix_fmt_out="yuv420p", fps=fps, codec="libx264",
        quality=6, output_params=["-movflags", "+faststart"])
    writer.send(None)
    for frame in frames:
        writer.send(np.ascontiguousarray(frame.astype(np.uint8)))
    writer.close()
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--model", default="styal/pointing-halo-multiturn-1e-merged")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--vivid", action="store_true",
                        help="paint the cubes with the trained flat colours, not the wood ones")
    parser.add_argument("--search", action="store_true",
                        help="also try the four neighbours, as the bench controller does")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    policy = VlmPolicy(args.model, device=args.device, max_new_tokens=FAST_TOKENS)
    lab = Lab(args.seed, persist=True, vivid=args.vivid)
    if not lab.load():
        raise SystemExit("no camera on disk")
    lab.set_mode("control")
    lab.reset_scene()

    frames = [frame_of(lab)]
    history: list[dict] = []
    transcript = {"task": args.task, "seed": args.seed, "turns": [], "stopped": None}
    primitives: list[str] = []
    first = True

    for _ in range(MAX_DECISIONS):
        while not lab.settled(0.02):
            lab.step(0.02)
        joints = np.asarray(lab.q[:5], dtype=float)
        grip = lab.measured_grip()
        roll = float(lab.q[4])
        instruction = args.task if first else "continue with the plan"
        state = lab.message
        if not first and goal_met(lab, args.task):
            state = f"{state} | {GOAL_CUE}"
        conversation = messages(instruction, joints, grip, roll, state, think=False)
        if history:
            conversation = [conversation[0]] + history + conversation[1:]
        image = np.asarray(lab.scene.render(camera="front", size=SIZE,
                                            axes=True)).copy()
        answer = policy([image], conversation, max_new_tokens=FAST_TOKENS)
        parsed = parse_primitive(answer)
        if not parsed.usable:
            transcript["turns"].append({"answer": answer, "error": parsed.error})
            transcript["stopped"] = f"unusable answer: {parsed.error}"
            break
        primitive = parsed.primitive.as_object()
        transcript["turns"].append({"answer": answer, "primitive": primitive,
                                    "state": lab.message})
        history += [
            {"role": "user", "content": [{"type": "text",
                                          "text": conversation[-1]["content"][-1]["text"]}]},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ]
        first = False
        print(f"-> {primitive}   (was: {lab.message})", flush=True)
        if primitive["action"] == "done":
            transcript["stopped"] = "done"
            break
        key = json.dumps(primitive, sort_keys=True)
        if primitives[-2:].count(key) == 2:
            transcript["stopped"] = "same action three times"
            break
        primitives.append(key)
        outcome = run_primitive(lab, primitive, frames, search=args.search)
        transcript["turns"][-1]["result"] = outcome["message"]
        transcript["turns"][-1]["search_offset"] = outcome.get("offset")
        print(f"   result: {outcome['message']}", flush=True)

    if transcript["stopped"] is None:
        transcript["stopped"] = f"hit the {MAX_DECISIONS} decision limit"
    print("stopped:", transcript["stopped"], flush=True)
    out = Path(args.out)
    written = write_video(frames, out)
    transcript["frames"] = len(frames)
    transcript["held_at_end"] = lab.held["name"] if lab.held else None
    written.with_suffix(".json").write_text(json.dumps(transcript, indent=1) + "\n")
    print(f"{len(frames)} frames -> {written}", flush=True)


if __name__ == "__main__":
    import os
    main()
    # MuJoCo's OSMesa renderer frees its context in a destructor that runs at interpreter
    # exit, after the context is already gone, and raises inside __del__. Exiting here
    # skips that teardown; the video and transcript are already on disk.
    os._exit(0)
