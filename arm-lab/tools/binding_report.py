"""Whether a bad point lands on another object in the same frame.

A miss of a few pixels is a precision problem; a miss of hundreds that sits on a
different object is a binding problem, and the two call for different data. This reads a
gallery's rows, groups them by frame and asks, for every miss over the threshold, whether
another labelled point in that frame is closer than the truth.

    ./.venv/bin/python tools/binding_report.py data/gallery-mixed-120/rows.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_objects(gallery: dict) -> dict[str, list[dict]]:
    """Every labelled point of a frame, from the rows scored on that frame."""
    objects: dict[str, list[dict]] = defaultdict(list)
    for row in gallery["scored"]:
        if not row["predicted"]:
            continue
        objects[row["image"]].append({
            "point": np.array(row["truth"], dtype=float),
            "colour": row.get("colour"),
            "size": row.get("size"),
            "shape": row.get("shape"),
        })
    return objects


def report(path: Path, threshold: float) -> None:
    gallery = json.load(open(path))
    objects = load_objects(gallery)
    misses = [r for r in gallery["scored"]
              if r["predicted"] and np.hypot(*(np.array(r["predicted"]) - r["truth"])) > threshold]

    on_another = 0
    for row in misses:
        predicted = np.array(row["predicted"], dtype=float)
        others = [o for o in objects[row["image"]]
                  if o["point"][0] != row["truth"][0] or o["point"][1] != row["truth"][1]]
        if not others:
            continue
        nearest = min(others, key=lambda o: np.hypot(*(predicted - o["point"])))
        gap_to_truth = np.hypot(*(predicted - np.array(row["truth"])))
        gap_to_other = np.hypot(*(predicted - nearest["point"]))
        hit = gap_to_other < gap_to_truth
        on_another += hit
        print(f"{gap_to_truth:6.1f} -> {nearest['size']} {nearest['colour']} {nearest['shape']} "
              f"at {gap_to_other:5.1f} px  {'OTHER OBJECT' if hit else 'empty space'}  "
              f"| asked {row['size']} {row['colour']} {row['shape']} {row['feature']}")

    print(f"\n{len(misses)} misses over {threshold:.0f} px of {len(gallery['scored'])} frames; "
          f"{on_another} land nearer another object than the asked one")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("rows", nargs="+", type=Path)
    parser.add_argument("--threshold", type=float, default=50.0)
    args = parser.parse_args()
    for path in args.rows:
        print(f"== {path}")
        report(path, args.threshold)


if __name__ == "__main__":
    sys.exit(main())
