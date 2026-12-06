"""The words of the touch skill: one instruction, and a pool of ways to say each move.

Every turn is drawn from a pool, so no two episodes read alike and the model cannot pass by
reciting one sentence. Nothing here knows about the simulator; it takes the facts the
recorder measured and returns text.
"""

from __future__ import annotations

INSTRUCTION = ("touch the {size} {colour} {shape}", "put your fingers on the {size} {colour} {shape}",
               "reach the {size} {colour} {shape} with the jaws",
               "bring the jaws onto the {size} {colour} {shape}",
               "make contact with the {size} {colour} {shape}",
               "go and touch the {size} {colour} {shape}")

APPROACH = {
    "top": ("I move above it.", "Heading over the top of it.", "Rising over it to line up.",
            "Swinging over the top.", "Coming in over it from here."),
    "left": ("I come in from its left.", "Approaching on the left side.",
             "Moving round to its left flank.", "Taking the left-hand side.",
             "Slipping in from the left of it."),
    "right": ("I come in from its right.", "Approaching on the right side.",
              "Moving round to its right flank.", "Taking the right-hand side.",
              "Slipping in from the right of it."),
    "front": ("I come at it from the front.", "Straight in from this side.",
              "Approaching along the far side.", "Taking it head-on.",
              "Coming in from the near edge."),
}

LIFT = ("It is across the table. Up first.", "Far. I lift clear before crossing.",
        "Too far to reach in one go — up and over.", "Off the table, then across to it.",
        "That is a long way. I rise clear first.")

FINAL = ("Closing the last millimetres — stop there.", "Tip to the face, and hold.",
         "Easing in until it meets, then still.", "Final approach: touch, stop.",
         "Taking up the last of the gap.", "Nearly there — one small move and done.",
         "Bringing the tip in and stopping on contact.", "One short move, then hold.")

MISS = ("That was the table, not it. Backing out.", "Missed — empty table beside it. Clearing off.",
        "Nothing there. Pulling back out.", "Wrong side of it. Backing away.",
        "I met bare table. Lifting off it.", "Short of it. Coming back off.")

REALIGN = ("Lined up again.", "Back over it.", "Square with it now.", "On the line this time.",
           "Re-aimed at it.", "Reset over the target.")


def instruction(rng, size: str, colour: str, shape: str) -> str:
    return str(rng.choice(INSTRUCTION)).format(size=size, colour=colour, shape=shape)


def approach(rng, which: str) -> str:
    return str(rng.choice(APPROACH[which]))
