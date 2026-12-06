"""Drive the waypoint policy headless, with the real weights, one line per decision.

The viewer's own loop with the browser left out: it loads the same model, builds the same
prompt from `vla/prompt.py`, sends the before/after pair from the fixed camera, and posts
whatever JSON the model answers. Prints each decision and how far it ended from the cube.

Rendering stays on the main thread (MuJoCo's renderer on macOS deadlocks otherwise), the
policy runs in the thread the engine already starts, and a watchdog ends the run.

    ./.venv/bin/python tools/try_act.py --seconds 150
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mj_play


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mistralai/Ministral-3-3B-Instruct-2512-BF16")
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--fps", type=float, default=1.0, help="decisions per second")
    parser.add_argument("--task", default="touch the red cube")
    args = parser.parse_args()

    engine = mj_play.Engine(seed=0, fps=30.0, policy_fps=args.fps, task=args.task,
                            autostart=True, system=True)
    engine.policy_request = args.model        # the engine's own worker loads it

    def monitor() -> None:
        """Print each answer as it comes, and each episode as it ends."""
        seen_answer = ""
        seen_episodes = 0
        while True:
            answer = engine.last_answer
            if answer != seen_answer:
                seen_answer = answer
                turn = engine.turns
                print(f"  turn {turn:2d}  {answer[:90]!r}  -> {engine.last}", flush=True)
            if engine.episodes != seen_episodes:
                seen_episodes = engine.episodes
                print(f"episode {engine.episodes}: {engine.result}, "
                      f"closest {engine.best_mm} mm", flush=True)
            time.sleep(0.2)

    threading.Thread(target=monitor, daemon=True).start()

    def watchdog() -> None:
        time.sleep(args.seconds)
        print(f"\nafter {args.seconds:.0f} s: {engine.episodes} episodes, "
              f"{engine.successes} touches, closest {engine.best_mm} mm, "
              f"{engine.turns} turns in the current one")
        print(f"last answer: {engine.last_answer[:120]!r}")
        sys.stdout.flush()
        os._exit(0)                            # the render loop owns the main thread

    threading.Thread(target=watchdog, daemon=True).start()
    engine.loop()


if __name__ == "__main__":
    main()
