"""What the table looks like, said in words, with every reference named.

"Near" on its own is not a fact. Near the gripper and near the base are different
places, and the arm moves in metres, so every depth statement says what it is near
and every side statement says what it is beside.

There are no numbers in here — not metres, not pixels, not counts written as digits.
A band against a named reference is something a person says, and the geometry can
check it exactly, which is what makes this corpus a measurement rather than a style.

The answers are built from positions, and the positions come from the recorder, so a
sentence can only be wrong if the arithmetic is wrong. That is the point: the model is
never asked to agree with a person's description of a picture.
"""

from __future__ import annotations

import numpy as np

# Bands, in metres, for the two references every scene has. They are chosen so the four
# props of a scene land in different bands often enough to be worth asking about.
# Equal thirds of the distance a prop actually lands at, measured over the patch the
# table gives (x -0.20..0.20, y 0.12..0.27) and the arm poses the recorder draws:
# 1.6-30.5 cm from the gripper, 12.8-32.3 cm from the base. The cuts are at the thirds
# of that *range*, not of the count, so every band is the same width: 9.7 cm from the
# gripper, 6.5 cm from the base. Equal counts made the middle band 4.5 cm wide, which is
# narrower than a 320-pixel picture can resolve, and the model answered it one time in
# three — the confusion matrix showed the middle collapsing into its neighbours.
GRIPPER_CLOSE, GRIPPER_MIDDLE = 0.112, 0.209
BASE_CLOSE, BASE_MIDDLE = 0.193, 0.258
COLOURS = ("red", "green", "blue", "yellow", "orange", "purple")

# Counts are words. A digit in an answer is a number the model could learn to recite.
NUMBER = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
          6: "six"}
ORDINAL = {1: "first", 2: "second", 3: "third", 4: "fourth"}

SIDE = {
    "left": ("to the gripper's left", "on the gripper's left", "left of the gripper",
             "off to the left of the gripper", "out to the gripper's left"),
    "right": ("to the gripper's right", "on the gripper's right", "right of the gripper",
              "off to the right of the gripper", "out to the gripper's right"),
    "ahead": ("straight out in front of the gripper", "in line with the gripper",
              "directly ahead of the gripper"),
}

# The same band said against each reference. Editing a pool is how the wording changes;
# none of these may drop the reference, or "near" stops meaning anything.
GRIPPER_BAND = {
    "close": ("close to the gripper", "right at the gripper", "just off the gripper",
              "almost within the gripper's grasp", "at the tips of the gripper"),
    "middle": ("at middle distance from the gripper", "halfway out from the gripper",
               "a little way from the gripper", "some way off the gripper"),
    "far": ("far from the gripper", "well beyond the gripper", "out past the gripper's reach",
            "a long way from the gripper"),
}
BASE_BAND = {
    "close": ("close to the arm's base", "close to the base of the arm",
              "close to the arm's foot", "right by the arm's base",
              "down by the arm's foot"),
    "middle": ("a little out from the arm's base", "a little out from the base of the arm",
               "a little out from the arm's foot", "about halfway out from the arm's base",
               "at middle distance from the arm's foot"),
    "far": ("far out from the arm's base", "far out from the base of the arm",
            "far out from the arm's foot", "a long way out from the arm's base",
            "well clear of the arm's foot"),
}

OPEN_Q = ("What do you see?", "What is on the table?", "Describe the table.",
          "Tell me what is there.", "What is in front of you?", "What is on the bench?",
          "Name what is on the table.", "What is lying there?")

INVENTORY = ("{N}. {items}.", "I see {items}.", "{items}.", "There {is_are} {items}.",
             "On the table: {items}.", "What I see is {items}.", "{items}, {n} in all.")

POSITION_Q = ("Where is {the}?", "Where is {the} relative to the gripper?",
              "Where does {the} sit?", "How would you place {the}?",
              "Tell me where {the} is.", "Where is {the} on the table?",
              "Where is {the} from your point of view?")

POSITION = ("It is {side}, {depth}.", "{Side}, and {depth}.",
            "I see it {side}, {depth}.", "{Depth}, {side}.",
            "The {size} {colour} {shape} sits {side}, {depth}.",
            "That one is {side}, {depth}.", "It rests {side}, {depth}.",
            "It is {side} and {depth}.", "From here: {side}, {depth}.",
            "It stands {side}, {depth}.", "It is {side}, {depth}, as I see it.")

NEIGHBOUR_Q = ("And the one beside it?", "What about its neighbour?",
               "And the thing next to that one?", "Which one is beside it?",
               "And the closest one to it?", "What is next to it?")

NEIGHBOUR = ("{the}, {side} and {depth}.", "{The} — {side}, {depth}.",
             "{The} is next: {side}, {depth}.", "Beside it is {the}, {side}, {depth}.",
             "{The}, {side} and {depth} — {relation}.")

YESNO_Q = ("Is {a} closer to the gripper than {b}?",
           "Does the gripper reach {a} before {b}?",
           "Is {a} nearer the gripper than {b} is?")

WHICH_Q = ("Which is nearer the gripper, {a} or {b}?",
           "Which sits closer to the gripper: {a} or {b}?",
           "Which of the two is closer to the gripper, {a} or {b}?")

YES_ANSWER = ("Yes — {a} is {a_band}, {b} is {b_band}.",
              "Yes. {A} is {a_band}; {b} is {b_band}.",
              "Yes — closer than {b}: {a_band}, while {b} is {b_band}.")
NO_ANSWER = ("No — {a} is {a_band}, {b} is {b_band}.",
             "No. {A} is {a_band}; {b} is {b_band}.",
             "No — the other way round: {b} is {b_band}, {a} is {a_band}.")

WHICH_ANSWER = ("{The}, {close_band}. {The_other} is {far_band}.",
                "{The} sits closer, {close_band}; {the_other} is {far_band}.",
                "The nearer one is {the}, {close_band}.")

# When both land in one band, "closer" and the band would contradict each other on the
# page: the model must not be taught to say "it is closer, though it is far".
WHICH_SAME = ("{The} is the nearer of the two, though both are {close_band}.",
              "{The} sits closer; both are {close_band}.",
              "The nearer one is {the} — both are {close_band}.")

BOX_Q = ("Is {the} closer to the gripper than the box?", "Is {the} nearer the gripper than the box is?",
         "Does {the} sit this side of the box?", "Is {the} beyond the box or before it?")

BOX_NEARER = ("Yes — this side of the box, {box_side}, and {depth}.",
              "Yes, nearer: {box_side}, {depth}.",
              "Yes — before the box, {box_side}, {depth}.")
BOX_FURTHER = ("No — beyond the box, {box_side}, and {depth}.",
               "No, further: past the box, {box_side}, {depth}.",
               "No — the far side of the box, {box_side}, {depth}.")

COUNT_Q = ("How many {shape}s are there?", "How many of them are {shape}s?",
           "Count the {shape}s for me.", "How many {shape}s can you see?")

# Size is asked, not confirmed. "Is there a small yellow cube?" can be answered by
# agreeing with the question — the scored model did exactly that, affirming a size that
# was not on the table, and a yes/no probe cannot be rescued by more data while the
# question offers its own answer.
SIZE_Q = ("What size is {the}?", "How big is {the}?", "What size is {the} — small, medium or large?")
SIZE_A = ("{Size}.", "It is {size}.", "{Size}, I would say.", "The {size} one.")
BIGGER_Q = ("Is {a} bigger than {b}?", "Is {b} smaller than {a}?")
BIGGER_A = ("{Yes_no} — {winner} is {winner_size}.",
            "{Yes_no}, {winner} is the {winner_size} one.",
            "{Yes_no}. {winner} is bigger.")
WHICH_SMALL_Q = ("Which one is small?", "Which of them is small?")
WHICH_SMALL_A = ("{The}.", "{The} is the small one.", "The small one is {the}.")

RANK = {"small": 0, "medium": 1, "large": 2}

# The jaws are a thing in the picture too, and every relative answer is measured from
# them. Asking where they are forces the model to find its own gripper instead of taking
# the reference for granted. Height bands are equal thirds of the 1.2-25 cm the recorder
# draws, the same rule as the depth bands.
JAW_LOW, JAW_HIGH = 0.091, 0.171
JAW_HEIGHT = {
    "low": ("low, just above the table", "low over the table", "down near the table"),
    "middle": ("at middle height over the table", "about halfway up from the table",
               "at a middling height above the table"),
    "high": ("high, well clear of the table", "high above the table", "raised well up"),
}

JAW_Q = ("Where are the jaws?", "Where is the gripper right now?", "Where are your jaws?")
JAW_A = ("Above the table, {box_side}, {height}.", "{Box_side}, and {height}.",
         "Above the table — {box_side}, {height}.", "{Box_side}; {height}.")
HEIGHT_Q = ("How high are the jaws?", "How far above the table are the jaws?",
            "How high is the gripper?")
HEIGHT_A = ("{Height}.", "They are {height}.", "{Height} above the table.",
            "The jaws are {height}.")
OVER_Q = ("Are the jaws over anything?", "Is anything under the jaws?",
          "What is under the jaws?")
OVER_YES = ("Yes — {thing} is under them.", "Yes, {thing}.",
            "{The_thing} is under the jaws.")
OVER_NO = ("No — they are over the empty table.", "Nothing — just the table.",
           "No, the table is clear under them.")
JAW_OF_Q = ("Are the jaws to the left or the right of {the}?",
            "Where are the jaws compared with {the}?")
JAW_OF_A = ("{side}, {depth}.", "{side} — {depth}.")
LEFT_Q = ("Is {a} to the left of {b}?", "Does {a} sit left of {b}?")
LEFT_YES = ("Yes — {a} is further left.", "Yes, {a} is left of it.")
LEFT_NO = ("No — {b} is the left one.", "No, the other way round: {b} is left.")
FURTHER_Q = ("Which is further from the arm's base, {a} or {b}?",
             "Which sits further out from the base, {a} or {b}?")
FURTHER_A = ("{The}, {band}.", "{The} — {band}.", "The further one is {the}, {band}.")


def article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def a_thing(prop: dict) -> str:
    return f"{article(prop['size'])} {prop['size']} {prop['colour']} {prop['shape']}"


def the_thing(prop: dict) -> str:
    return f"the {prop['size']} {prop['colour']} {prop['shape']}"


def capitalise(text: str) -> str:
    return text[:1].upper() + text[1:]


def side_of(prop: dict, jaws) -> str:
    offset = prop["x"] - jaws[0]
    return "left" if offset < -0.02 else ("right" if offset > 0.02 else "ahead")


def band(distance: float, close: float, middle: float) -> str:
    return "close" if distance < close else ("middle" if distance < middle else "far")


def from_gripper(prop: dict, jaws) -> float:
    return float(np.hypot(prop["x"] - jaws[0], prop["y"] - jaws[1]))


def from_base(prop: dict) -> float:
    return float(np.hypot(prop["x"], prop["y"]))


def side_phrase(prop: dict, jaws, rng) -> str:
    return str(rng.choice(SIDE[side_of(prop, jaws)]))


def gripper_phrase(prop: dict, jaws, rng) -> str:
    return str(rng.choice(GRIPPER_BAND[band(from_gripper(prop, jaws), GRIPPER_CLOSE, GRIPPER_MIDDLE)]))


def base_phrase(prop: dict, rng) -> str:
    return str(rng.choice(BASE_BAND[band(from_base(prop), BASE_CLOSE, BASE_MIDDLE)]))


def box_side(prop: dict, box: dict) -> str:
    offset = prop["x"] - box["x"]
    return "to its left" if offset < -0.03 else ("to its right" if offset > 0.03 else "in line with it")


def position_answer(prop: dict, jaws, rng) -> str:
    """Side against the gripper, depth against the base: two references, no repeat."""
    return capitalise(str(rng.choice(POSITION)).format(
        side=side_phrase(prop, jaws, rng), depth=base_phrase(prop, rng),
        Side=capitalise(side_phrase(prop, jaws, rng)),
        Depth=capitalise(base_phrase(prop, rng)),
        size=prop["size"], colour=prop["colour"], shape=prop["shape"]))


def gripper_answer(prop: dict, jaws, rng) -> str:
    return capitalise(str(rng.choice(POSITION)).format(
        side=side_phrase(prop, jaws, rng), depth=gripper_phrase(prop, jaws, rng),
        Side=capitalise(side_phrase(prop, jaws, rng)),
        Depth=capitalise(gripper_phrase(prop, jaws, rng)),
        size=prop["size"], colour=prop["colour"], shape=prop["shape"]))


def items_phrase(props: list[dict], box: dict) -> str:
    words = [a_thing(prop) for prop in props] + [f"{article(box['colour'])} {box['colour']} box"]
    if len(words) == 1:
        return words[0]
    return ", ".join(words[:-1]) + " and " + words[-1]


def inventory_answer(props: list[dict], box: dict, rng) -> str:
    count = len(props) + 1
    return capitalise(str(rng.choice(INVENTORY)).format(
        items=items_phrase(props, box), n=NUMBER.get(count, str(count)),
        N=capitalise(NUMBER.get(count, str(count))),
        is_are="is" if count == 1 else "are"))


def nearest(prop: dict, props: list[dict]) -> dict:
    others = [other for other in props if other is not prop]
    return min(others, key=lambda other: np.hypot(other["x"] - prop["x"], other["y"] - prop["y"]))


def neighbour_answer(asked: dict, friend: dict, jaws, rng) -> str:
    """The object beside the one just discussed, related to it as well as to the scene."""
    relation = ("closer to the gripper than it" if from_gripper(friend, jaws) < from_gripper(asked, jaws)
                else "further from the gripper than it")
    return capitalise(str(rng.choice(NEIGHBOUR)).format(
        the=the_thing(friend), The=capitalise(the_thing(friend)),
        side=side_phrase(friend, jaws, rng), depth=base_phrase(friend, rng),
        relation=relation))


def compare_answer(first: dict, second: dict, jaws, rng, which: bool) -> str:
    """`which` asks for the nearer object; otherwise the question is a yes/no about the first."""
    a, b = from_gripper(first, jaws), from_gripper(second, jaws)
    nearer, further = (first, second) if a < b else (second, first)
    if which:
        close_band = band(from_gripper(nearer, jaws), GRIPPER_CLOSE, GRIPPER_MIDDLE)
        far_band = band(from_gripper(further, jaws), GRIPPER_CLOSE, GRIPPER_MIDDLE)
        pool = WHICH_ANSWER if close_band != far_band else WHICH_SAME
        return capitalise(str(rng.choice(pool)).format(
            the=the_thing(nearer), The=capitalise(the_thing(nearer)),
            the_other=the_thing(further), The_other=capitalise(the_thing(further)),
            close_band=gripper_phrase(nearer, jaws, rng),
            far_band=gripper_phrase(further, jaws, rng)))
    pool = YES_ANSWER if a < b - 0.004 else NO_ANSWER
    return capitalise(str(rng.choice(pool)).format(
        a=the_thing(first), A=capitalise(the_thing(first)), b=the_thing(second),
        a_band=gripper_phrase(first, jaws, rng), b_band=gripper_phrase(second, jaws, rng)))


def box_answer(prop: dict, box: dict, jaws, rng) -> str:
    """Whether the prop is this side of the box or beyond it, checked, not assumed."""
    nearer = from_gripper(prop, jaws) < from_gripper(box, jaws)
    return capitalise(str(rng.choice(BOX_NEARER if nearer else BOX_FURTHER)).format(
        box_side=box_side(prop, box), depth=base_phrase(prop, rng),
        side=side_phrase(prop, jaws, rng)))


def count_answer(props: list[dict], shape: str) -> str:
    count = sum(1 for prop in props if prop["shape"] == shape)
    return capitalise(NUMBER.get(count, str(count))) + "."


def size_answer(prop: dict, rng) -> str:
    return capitalise(str(rng.choice(SIZE_A)).format(
        size=prop["size"], Size=capitalise(prop["size"])))


def bigger_answer(first: dict, second: dict, rng) -> str:
    winner, loser = (first, second) if RANK[first["size"]] > RANK[second["size"]] else (second, first)
    asked_first = first
    yes = winner is asked_first
    return capitalise(str(rng.choice(BIGGER_A)).format(
        Yes_no="Yes" if yes else "No", winner=the_thing(winner), winner_size=winner["size"]))


def which_small_answer(props: list[dict], rng) -> tuple[str, str]:
    small = [prop for prop in props if prop["size"] == "small"]
    prop = small[0]
    return (str(rng.choice(WHICH_SMALL_Q)),
            capitalise(str(rng.choice(WHICH_SMALL_A)).format(
                The=capitalise(the_thing(prop)), the=the_thing(prop))))



def height_band(z: float) -> str:
    return "low" if z < JAW_LOW else ("middle" if z < JAW_HIGH else "high")


def height_phrase(z: float, rng) -> str:
    return str(rng.choice(JAW_HEIGHT[height_band(z)]))


def jaw_box_side(jaws, box: dict) -> str:
    dx, dy = jaws[0] - box["x"], jaws[1] - box["y"]
    if float(np.hypot(dx, dy)) < 0.06:
        return "over the box"
    if abs(dx) > abs(dy):
        return "left of the box" if dx < 0 else "right of the box"
    return "in front of the box" if dy < 0 else "behind the box"


def jaw_place_turn(box: dict, jaws, rng) -> tuple[str, str]:
    return (str(rng.choice(JAW_Q)), capitalise(str(rng.choice(JAW_A)).format(
        box_side=jaw_box_side(jaws, box), Box_side=capitalise(jaw_box_side(jaws, box)),
        height=height_phrase(jaws[2], rng))))


def jaw_height_turn(jaws, rng) -> tuple[str, str]:
    return (str(rng.choice(HEIGHT_Q)), capitalise(str(rng.choice(HEIGHT_A)).format(
        height=height_phrase(jaws[2], rng), Height=capitalise(height_phrase(jaws[2], rng)))))


def jaw_over_turn(props: list[dict], jaws, rng) -> tuple[str, str]:
    under = [prop for prop in props
             if float(np.hypot(prop["x"] - jaws[0], prop["y"] - jaws[1])) < 0.06]
    if under:
        prop = min(under, key=lambda item: np.hypot(item["x"] - jaws[0], item["y"] - jaws[1]))
        return (str(rng.choice(OVER_Q)), capitalise(str(rng.choice(OVER_YES)).format(
            thing=the_thing(prop), The_thing=capitalise(the_thing(prop)))))
    return str(rng.choice(OVER_Q)), capitalise(str(rng.choice(OVER_NO)))


def jaw_of_turn(props: list[dict], jaws, rng) -> tuple[str, str]:
    """The relation said from the jaws' end rather than the object's — the same fact, flipped."""
    prop = props[int(rng.integers(len(props)))]
    dx, dy = jaws[0] - prop["x"], jaws[1] - prop["y"]
    if abs(dx) < 0.03:
        side = "In line with it"
    else:
        side = "Right of it" if dx > 0 else "Left of it"
    depth = "and a little further back" if dy > 0 else "and a little nearer"
    return (str(rng.choice(JAW_OF_Q)).format(the=the_thing(prop)),
            capitalise(str(rng.choice(JAW_OF_A)).format(side=side, depth=depth)))


def jaw_turn(props: list[dict], box: dict, jaws, rng) -> tuple[str, str]:
    roll = rng.random()
    if roll < 0.30:
        return jaw_place_turn(box, jaws, rng)
    if roll < 0.60:
        return jaw_height_turn(jaws, rng)
    if roll < 0.80:
        return jaw_over_turn(props, jaws, rng)
    return jaw_of_turn(props, jaws, rng)


def separated_pair(props: list[dict], key, rng, gap: float = 0.04):
    """Two objects far enough apart on `key` that the comparison has one honest answer."""
    for _ in range(12):
        first, second = (props[i] for i in rng.choice(len(props), size=2, replace=False))
        if abs(key(first) - key(second)) >= gap:
            return first, second
    ordered = sorted(props, key=key)
    return ordered[0], ordered[-1]


def left_of_turn(props: list[dict], rng) -> tuple[str, str]:
    first, second = separated_pair(props, lambda prop: prop["x"], rng)
    if rng.random() < 0.5:
        first, second = second, first
    yes = first["x"] < second["x"]
    pool = LEFT_YES if yes else LEFT_NO
    return (str(rng.choice(LEFT_Q)).format(a=the_thing(first), b=the_thing(second)),
            capitalise(str(rng.choice(pool)).format(a=the_thing(first), b=the_thing(second))))


def further_turn(props: list[dict], rng) -> tuple[str, str]:
    first, second = separated_pair(props, from_base, rng)
    further = first if from_base(first) > from_base(second) else second
    return (str(rng.choice(FURTHER_Q)).format(a=the_thing(first), b=the_thing(second)),
            capitalise(str(rng.choice(FURTHER_A)).format(
                the=the_thing(further), The=capitalise(the_thing(further)),
                band=base_phrase(further, rng))))


def conversation(props: list[dict], box: dict, jaws, rng) -> list[tuple[str, str]]:
    """Five or six turns about one picture, each asking something the picture answers.

    The third turn refers to the object of the second by "it", so the model has to carry
    the answer forward; the jaws get a turn of their own, because every relative answer is
    measured from them and a model that cannot find its own gripper is guessing the frame.
    """
    turns: list[tuple[str, str]] = []

    if rng.random() < 0.5:
        turns.append((str(rng.choice(OPEN_Q)), inventory_answer(props, box, rng)))

    asked = props[int(rng.integers(len(props)))]
    turns.append((str(rng.choice(POSITION_Q)).format(the=the_thing(asked)),
                  position_answer(asked, jaws, rng)))

    friend = nearest(asked, props)
    turns.append((str(rng.choice(NEIGHBOUR_Q)), neighbour_answer(asked, friend, jaws, rng)))

    roll = rng.random()
    if roll < 0.40:
        other = props[int(rng.integers(len(props)))]
        if other is asked:
            other = friend
        which = rng.random() < 0.5
        question = str(rng.choice(WHICH_Q if which else YESNO_Q)).format(
            a=the_thing(asked), b=the_thing(other))
        turns.append((question, compare_answer(asked, other, jaws, rng, which)))
    elif roll < 0.70:
        turns.append(left_of_turn(props, rng))
    elif roll < 0.85:
        turns.append(further_turn(props, rng))
    else:
        turns.append((str(rng.choice(BOX_Q)).format(the=the_thing(asked)),
                      box_answer(asked, box, jaws, rng)))

    turns.append(jaw_turn(props, box, jaws, rng))

    if rng.random() < 0.5:
        shape = str(rng.choice(sorted({prop["shape"] for prop in props})))
        turns.append((str(rng.choice(COUNT_Q)).format(shape=shape), count_answer(props, shape)))
    else:
        turns.append(size_turn(props, rng))
    return turns


def size_turn(props: list[dict], rng) -> tuple[str, str]:
    """A question about size that cannot be answered by agreeing with the question."""
    small = [prop for prop in props if prop["size"] == "small"]
    roll = rng.random()
    if roll < 0.30 and len(small) == 1:
        return which_small_answer(props, rng)
    if roll < 0.65 and len(props) >= 2:
        first, second = (props[i] for i in rng.choice(len(props), size=2, replace=False))
        return (str(rng.choice(BIGGER_Q)).format(a=the_thing(first), b=the_thing(second)),
                bigger_answer(first, second, rng))
    prop = props[int(rng.integers(len(props)))]
    return (str(rng.choice(SIZE_Q)).format(the=the_thing(prop)), size_answer(prop, rng))


def single_turn(props: list[dict], box: dict, jaws, rng) -> tuple[str, str]:
    """One self-contained question: the shape the action policy is asked in.

    Never a follow-up. "And the one beside it?" is answerable only from the conversation,
    so putting it here would train a model that answers it from context alone — and the
    action policy sees one question and one picture, with no context to lean on.
    """
    kind = str(rng.choice(("open", "position", "count", "size", "box", "jaw")))
    if kind == "open":
        return str(rng.choice(OPEN_Q)), inventory_answer(props, box, rng)
    prop = props[int(rng.integers(len(props)))]
    if kind == "position":
        return (str(rng.choice(POSITION_Q)).format(the=the_thing(prop)),
                position_answer(prop, jaws, rng))
    if kind == "box":
        return (str(rng.choice(BOX_Q)).format(the=the_thing(prop)),
                box_answer(prop, box, jaws, rng))
    if kind == "jaw":
        return jaw_turn(props, box, jaws, rng)
    if kind == "count":
        shape = str(rng.choice(sorted({item["shape"] for item in props})))
        return str(rng.choice(COUNT_Q)).format(shape=shape), count_answer(props, shape)
    return size_turn(props, rng)
