from __future__ import annotations

import numpy as np

from mj.executor import MujocoArm
from robot.control import Executor
from mj.scene import GRIPPER_OPEN, GRIPPER_SHUT, Scene
from robot.kinematics import ready_q, tcp_pose
from robot.model import arm_state
from vla.parse import parse_answer
from vla.prompt import SYSTEM, messages
from vla.schema import LIMITS, WAYPOINTS, Answer, Waypoint

GOOD = ('The blue cube is just right of centre.\n'
        '{"x": 0.22, "y": -0.03, "z": 0.06, "grip": 0.0, "seconds": 0.6, "roll": 0.0}')


def test_an_object_answer_keeps_its_names():
    answer = parse_answer(GOOD)
    point = answer.waypoints[0]
    assert point.as_object() == {"x": 0.22, "y": -0.03, "z": 0.06, "grip": 0.0, "roll": 0.0}


def test_a_positional_array_is_still_read():
    """It was the contract before; an answer written that way is not worth losing."""
    answer = parse_answer("Here.\n[[0.22, -0.03, 0.06, 0.0, 0.6, 0.0]]")
    assert answer.usable and answer.complete
    assert answer.waypoints[0].z == 0.06


def test_a_missing_key_is_named_rather_than_guessed():
    answer = parse_answer('Go.\n{"y": -0.2, "z": 0.065}')
    assert not answer.usable
    assert answer.error and "x" in answer.error


def test_a_missing_roll_holds_the_current_one():
    answer = parse_answer('Go.\n{"x": 0.0, "y": -0.2, "z": 0.065, "grip": 1.0}',
                          fallback_roll=-0.128)
    assert answer.usable and not answer.complete
    assert answer.waypoints[0].roll == -0.128
    assert "defaulted" in answer.notes[0]


def test_one_waypoint_is_a_complete_answer():
    answer = parse_answer(GOOD)
    assert answer.usable and answer.complete
    assert len(answer.waypoints) == WAYPOINTS == 1
    assert answer.thought.startswith("The blue cube")
    assert answer.waypoints[0].z == 0.06


def test_a_list_of_several_waypoints_is_usable_but_not_complete():
    """The contract is one move per turn; more than one is executed but counts as off-format."""
    answer = parse_answer("Here goes.\n[[0.2, 0.0, 0.1, 0.0, 0.5, 0.0], [0.2, 0.0, 0.07, 1.0, 0.4, 0.0]]")
    assert answer.usable and not answer.complete
    assert answer.notes and len(answer.waypoints) == 2


def test_prose_without_an_array_is_rejected_rather_than_guessed():
    answer = parse_answer("I would pick up the red cube and put it in the box.")
    assert not answer.usable and answer.error
    assert answer.waypoints == ()


def test_out_of_range_values_are_clamped_and_reported():
    wild = '{"x": 0.22, "y": -0.03, "z": 0.9, "grip": 3.0, "roll": -9.0}'
    answer = parse_answer(GOOD.split("\n")[0] + "\n" + wild)
    assert answer.usable and not answer.complete
    assert len(answer.clamped) == 3
    first = answer.waypoints[0]
    assert first.x == 0.22                       # inside the box, left alone
    assert first.z == LIMITS["z"][1] and first.grip == 1.0
    assert first.roll == LIMITS["roll"][0]


def test_the_prompt_carries_the_state_and_the_limits():
    joints = np.array([0.0, -0.56, 0.57, 1.56, -0.13])
    conversation = messages("put the red cube in the box", joints, 0.0, -0.13, "home")
    assert [message["role"] for message in conversation] == ["system", "user"]
    text = conversation[-1]["content"][1]["text"]
    assert "-0.560" in text and "Grip: 0.00" in text and "home" in text
    assert "put the red cube in the box" in text
    assert "one JSON object" in SYSTEM


def test_a_chunk_moves_the_tool_and_closes_the_jaws():
    scene = Scene(seed=0)
    arm = arm_state()
    scene.set_joints(ready_q(arm), 0.0)
    scene.control(1.0)
    before, _ = tcp_pose(arm, scene.joints()[:5])

    # A chunk over the pose the arm is actually in: down, close, back up.
    right, forward, _ = scene.control_axes()
    x = float(before @ right)
    y = float(before @ forward)
    # Waypoints are where the jaws grip: 0.07 travels, 0.02 is either side of a cube.
    moves = tuple(
        Waypoint(x=round(x, 3), y=round(y, 3), z=z, grip=grip, roll=0.0)
        for z, grip in ((0.07, 0.65), (0.02, 0.65), (0.02, 1.0), (0.07, 1.0)))
    answer = Answer(thought="The cube is under the jaws.", waypoints=moves)
    executor = Executor(MujocoArm(scene, arm), arm)
    steps = executor.plan(answer)
    assert all(step.reached for step in steps), [step.note for step in steps]

    lowest = [before[2]]
    playback = executor.play(steps, on_tick=lambda: lowest.append(
        float(tcp_pose(arm, scene.joints()[:5])[0][2])))

    after, _ = tcp_pose(arm, playback.finished)
    assert min(lowest) < before[2] - 0.03, "the chunk never descended to the cube"
    assert after[2] > min(lowest), "the chunk did not lift back up"
    assert after[2] >= min(lowest) - 1e-6, "the chunk did not come back up"
    assert not playback.short
    assert playback.last.startswith("ok")
    # there is no cube under these jaws, so closing on air must be reported as such
    assert "closed empty" in playback.last, playback.last
    assert np.isclose(float(scene.data.ctrl[5]), GRIPPER_SHUT, atol=0.25), "the jaws did not close"
    assert float(scene.data.ctrl[5]) < GRIPPER_OPEN


def test_an_unreachable_waypoint_is_played_short_rather_than_frozen():
    scene = Scene(seed=0)
    arm = arm_state()
    scene.set_joints(ready_q(arm), 0.0)
    scene.control(1.0)
    before, _ = tcp_pose(arm, scene.joints()[:5])

    answer = parse_answer("far\n[[0.9, 0.0, 0.12, 0.0, 0.4, 0.0]]")
    executor = Executor(MujocoArm(scene, arm), arm)
    steps = executor.plan(answer)
    assert not steps[0].reached and steps[0].note
    playback = executor.play(steps)
    after, _ = tcp_pose(arm, playback.finished)
    assert np.linalg.norm(after - before) > 0.01, "the arm refused to move at all"
    assert playback.short and playback.last.startswith("short")


def test_a_chunk_can_be_stopped_part_way():
    """Pausing must abandon the chunk where it is, not finish it first."""
    scene = Scene(seed=0)
    arm = arm_state()
    scene.set_joints(ready_q(arm), 0.0)
    scene.control(1.0)
    before, _ = tcp_pose(arm, scene.joints()[:5])

    right, forward, _ = scene.control_axes()
    x, y = float(before @ right), float(before @ forward)
    answer = parse_answer("down\n"
                          f"[[{x}, {y}, 0.065, 1.0, 1.0, 0.0]]")
    executor = Executor(MujocoArm(scene, arm), arm)
    ticks = [0]

    def stop_after_five():
        ticks[0] += 1
        return ticks[0] > 5

    playback = executor.play(executor.plan(answer), should_stop=stop_after_five)
    after, _ = tcp_pose(arm, playback.finished)
    assert playback.stopped
    assert np.linalg.norm(after - before) < 0.02, "the chunk ran on after the stop"
