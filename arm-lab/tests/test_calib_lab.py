"""The whole calibration loop with a person replaced by a perfect clicker."""

from __future__ import annotations

import numpy as np
import pytest

from tools import calib_lab


@pytest.fixture()
def lab():
    return calib_lab.Lab(0)          # one scene per test: no state carried between them


def _click_the_tip(lab, rng, noise: float = 1.0, control: bool = True):
    for _ in range(len(lab.poses)):
        lab.settle()                      # the picture shows where the arm is, not where it goes
        seen = lab.scene.project(np.array([lab.tip()]), name="front", size=640)[0]
        lab.click(*(seen + rng.normal(scale=noise, size=2)))
    if control:
        lab.settle()
        lab.set_mode("control")


def _bisect(lab, cube):
    """Answer the occlusion question the way a person watching the picture would."""
    for _ in range(16):
        origin, direction = calib_lab.calib.ray(lab.projection, *lab.target)
        where = float((cube - origin) @ direction)
        if abs(lab.lam - where) < 0.004:
            lab.probe("contact")
            lab.settle()
            return
        lab.probe("front" if lab.lam < where else "behind")
        lab.settle()


def test_a_grasped_cube_is_lifted_and_reported_as_held(lab):
    lab.reset_scene()
    """The second frame must look like the frame the model was trained on: arm up, cube in."""
    cube = np.asarray(lab.scene.state().cubes["green_cube"], dtype=float)
    lab.contact_mm, lab.closed_pct = 8.0, 85.0
    lab._decide_grasp("green_cube", cube)
    assert lab.held is not None and lab.held["name"] == "green_cube"
    assert lab.close_then, "a grasped cube must be lifted"

    # the wording the training conversations used, taken from the carry score
    lab.carry = {"name": "green_cube", "kind": "pick", "ready": True,
                 "contact_mm": 8.0, "closed_pct": 85.0, "point": cube.copy()}
    lab.target_world = cube.copy()
    lab._score_carry()
    assert lab.message == "holding the green cube above the bench, jaws closed"
    assert lab.carry is None

    # the cube rides the jaws, so the next frame shows it held
    before = np.asarray(lab.scene.state().cubes["green_cube"], dtype=float).copy()
    lab.q = lab.q + np.array([0.0, 0.05, 0.0, 0.0, 0.0])
    lab._follow_held()
    after = np.asarray(lab.scene.state().cubes["green_cube"], dtype=float)
    assert float(np.linalg.norm(after - before)) > 0.005


def test_a_missed_grasp_holds_nothing(lab):
    """The grasp is decided by where the jaws stopped, not by having commanded a shut."""
    lab.reset_scene()
    cube = np.asarray(lab.scene.state().cubes["green_cube"], dtype=float)
    lab.contact_mm, lab.closed_pct = 30.0, 85.0    # shut 30 mm away from the cube
    lab._decide_grasp("green_cube", cube)
    assert lab.held is None

    lab.contact_mm, lab.closed_pct = 6.0, 100.0    # close, nothing between the jaws
    lab._decide_grasp("green_cube", cube)
    assert lab.held is None


def test_a_release_says_the_cube_is_on_the_bench(lab):
    lab.reset_scene()
    cube = np.asarray(lab.scene.state().cubes["green_cube"], dtype=float)
    lab.contact_mm, lab.closed_pct = 7.0, 84.0
    lab._decide_grasp("green_cube", cube)
    lab.place_name = lab.held["name"]
    lab.target_grip = 0.0
    lab.grip = 0.0
    lab.queue = []
    lab.target_q = None
    lab.step(0.02)
    assert lab.held is None
    assert lab.message == "the green cube is on the bench, jaws open"


def test_a_place_with_empty_jaws_is_refused(lab):
    """Placing nothing is a mistake, not an action: say so instead of touring the bench."""
    _click_the_tip(lab, np.random.default_rng(0))
    before = lab.q.copy()
    lab.command("place", 320, 300)
    assert lab.held is None
    assert "nothing is held" in lab.message
    assert lab.warn
    assert np.array_equal(lab.q, before)
    assert not lab.queue and lab.release is False


def test_done_stops_without_moving_the_arm(lab):
    before = lab.q.copy()
    lab.request({"primitive": {"action": "done"}})
    lab.drain()
    assert lab.message == "plan complete"
    assert np.array_equal(lab.q, before)


def test_control_refuses_before_the_camera_exists(lab):
    assert lab.mode == "calibrate"
    lab.set_mode("control")
    assert lab.mode == "calibrate" and lab.warn
    for _ in range(3):
        lab.click(*lab.scene.project(np.array([lab.tip()]), name="front", size=640)[0])
    lab.set_mode("control")
    assert lab.mode == "calibrate"           # three clicks are not a camera


def test_clicks_alone_locate_the_camera(lab):
    rng = np.random.default_rng(0)
    _click_the_tip(lab, rng, control=False)
    assert lab.projection is not None
    assert lab.fit_error < 2.0                 # the fit is always good; this is the floor
    assert lab.held_error < 6.0                # four poses the fit never saw
    assert lab.centre_error < 30.0             # millimetres, against the simulator's camera


def test_a_click_becomes_an_argument_the_arm_executes(lab):
    """Click the cube's pixel and say `pick`: the jaws go there and shut on it."""
    _click_the_tip(lab, np.random.default_rng(0))
    # the green cube is well inside the workspace; the blue one sits at the edge of reach
    cube = np.asarray(lab.scene.state().cubes["green_cube"], dtype=float)
    pixel = lab.scene.project(np.array([cube]), name="front", size=640)[0]
    lab.click(*pixel, action="pick")
    lab.settle(limit=30.0)      # the wall-clock limit, not the motion, was running out
    assert lab.arg == {"action": "pick", "pixel": [int(round(pixel[0])), int(round(pixel[1]))]}
    assert lab.contact_mm is not None
    assert lab.contact_mm < 35.0               # a 30 mm cube: this is on it
    # a pick either holds the cube and says so, or reports why it did not; it must not
    # leave the caller unable to tell which
    assert "closed" in lab.message or "holding" in lab.message
    if "holding" in lab.message:
        assert float(lab.fixed_tip()[2]) > 0.05
    assert "empty" not in lab.message
    # the aim is deliberately 10 mm toward the fixed jaw so the pads straddle the cube,
    # so the table's own point sits that much off its centre
    assert abs(float(lab.tip(1.0)[0] - cube[0])) < 0.06
    assert abs(float(lab.tip(1.0)[1] - cube[1])) < 0.06


def test_go_hovers_above_the_same_pixel(lab):
    _click_the_tip(lab, np.random.default_rng(0))
    # the green cube is nearer the base, so a 7.5 cm hover is inside the arm's reach
    cube = np.asarray(lab.scene.state().cubes["green_cube"], dtype=float)
    lab.click(*lab.scene.project(np.array([cube]), name="front", size=640)[0], action="go")
    lab.settle()
    assert lab.target_world is not None
    height = float(lab.target_world[2])
    # the hover is 7.5 cm if the arm can manage it, and lower when it cannot
    assert calib_lab.BENCH_Z < height <= calib_lab.HEIGHTS["go"]
    assert height > 0.03                      # at the near edge of the reach that is all
    # the aim picks whichever point between the fingers the arm can actually reach: the
    # open one hangs 5 cm to the side, the shut one sits on the tool axis
    open_tip, shut_tip = lab.tip(0.0), lab.tip(1.0)
    aimed = min((open_tip, shut_tip),
                key=lambda p: float(np.linalg.norm(p - lab.target_world)))
    assert abs(float(aimed[0] - lab.target_world[0])) < 0.02
    assert abs(float(aimed[1] - lab.target_world[1])) < 0.02
    assert float(aimed[2]) > calib_lab.BENCH_Z + 0.010   # the near edge of the reach


def test_a_place_is_executed_below_the_pixel_the_model_wrote(lab):
    """The calibration is applied on execution, so the model's own error stays visible."""
    _click_the_tip(lab, np.random.default_rng(0))
    cube = np.asarray(lab.scene.state().cubes["blue_cube"], dtype=float)
    pixel = lab.scene.project(np.array([cube]), name="front", size=640)[0]
    lab.command("place", float(pixel[0]), float(pixel[1]))
    assert lab.target == (int(round(pixel[0])),
                          int(round(pixel[1] + calib_lab.PLACE_PIXEL_OFFSET[1])))


def test_requests_run_in_order_without_a_socket(lab):
    """The HTTP thread only queues; the thread that owns MuJoCo applies. Same code path."""
    _click_the_tip(lab, np.random.default_rng(0))
    cube = np.asarray(lab.scene.state().cubes["blue_cube"], dtype=float)
    pixel = lab.scene.project(np.array([cube]), name="front", size=640)[0]
    lab.request({"click": (pixel[0], pixel[1]), "action": "pick"})
    lab.drain()
    lab.settle()
    assert lab.contact_mm is not None and lab.contact_mm < 50.0   # blue is at the edge


def test_touch_reaches_the_cube_without_closing(lab):
    _click_the_tip(lab, np.random.default_rng(0))
    cube = np.asarray(lab.scene.state().cubes["blue_cube"], dtype=float)
    lab.click(*lab.scene.project(np.array([cube]), name="front", size=640)[0],
              action="touch")
    lab.settle(limit=12)
    assert lab.contact_mm is not None
    # reaching the bench at the far corner costs a few centimetres: the arm cannot put
    # its pinch point below about 3 cm everywhere, and the report says so
    assert lab.contact_mm < 70.0
    assert abs(float(lab.grip) - 0.0) < 0.2    # the jaws never closed


def test_push_takes_an_object_and_a_destination_and_moves_it_along_the_line(lab):
    _click_the_tip(lab, np.random.default_rng(0))
    start = np.asarray(lab.scene.state().cubes["green_cube"], dtype=float).copy()
    goal = start + np.array([0.075, 0.0, 0.0])
    object_pixel = lab.scene.project(np.array([start]), name="front", size=640)[0]
    toward_pixel = lab.scene.project(np.array([goal]), name="front", size=640)[0]

    lab.click(*object_pixel, action="push")
    assert lab.push_from is not None
    assert lab.arg == {"action": "push",
                       "object": [int(round(object_pixel[0])),
                                  int(round(object_pixel[1]))],
                       "toward": None}
    lab.click(*toward_pixel, action="push")
    assert lab.push_from is None
    assert lab.arg["action"] == "push" and lab.arg["toward"] is not None
    lab.settle(limit=25)

    end = np.asarray(lab.scene.state().cubes["green_cube"], dtype=float)
    unit = (goal - start)[:2] / np.linalg.norm((goal - start)[:2])
    moved = (end - start)[:2]
    along = float(moved @ unit)
    off = float(np.linalg.norm(moved - along * unit))
    assert along > 0.030                 # it went toward the destination
    assert off < 0.040                   # and not mostly sideways
    assert "moved" in lab.message and not lab.warn


def test_repeating_the_same_touch_still_reports_a_finite_distance(lab):
    _click_the_tip(lab, np.random.default_rng(0))
    cube = np.asarray(lab.scene.state().cubes["green_cube"], dtype=float)
    pixel = lab.scene.project(np.array([cube]), name="front", size=640)[0]
    for _ in range(2):
        lab.click(*pixel, action="touch")
        lab.settle(limit=20)
        assert lab.contact_mm is not None and np.isfinite(lab.contact_mm)


def test_the_jaws_wait_to_open_until_the_fingertip_is_high(lab):
    _click_the_tip(lab, np.random.default_rng(0))
    cube = np.asarray(lab.scene.state().cubes["green_cube"], dtype=float)
    pixel = lab.scene.project(np.array([cube]), name="front", size=640)[0]
    lab.click(*pixel, action="pick")
    lab.settle(limit=25)
    assert lab.grip > 0.90                 # shut on the cube, near the bench
    assert float(lab.tip()[2]) < calib_lab.JAW_SAFE_Z

    goal = cube + np.array([0.0, 0.06, 0.075])
    lab.click(*lab.scene.project(np.array([goal]), name="front", size=640)[0], action="go")
    opened_at = None
    for _ in range(4000):
        lab.step(0.02)
        if lab.grip < 0.95:
            opened_at = float(lab.tip()[2])
            break
        assert not lab.settled(0.02)
    assert opened_at is not None
    assert opened_at >= calib_lab.JAW_SAFE_Z - 0.001
    lab.settle(limit=20)
    assert lab.grip < 0.05


def test_an_unreachable_push_is_refused_before_moving(lab):
    _click_the_tip(lab, np.random.default_rng(0))
    start = np.asarray(lab.scene.state().cubes["red_cube"], dtype=float)
    goal = start + np.array([-0.070, 0.0, 0.0])   # behind it is past the right edge
    object_pixel = lab.scene.project(np.array([start]), name="front", size=640)[0]
    toward_pixel = lab.scene.project(np.array([goal]), name="front", size=640)[0]
    lab.request({"primitive": {
        "action": "push",
        "object": [float(object_pixel[0]), float(object_pixel[1])],
        "toward": [float(toward_pixel[0]), float(toward_pixel[1])],
    }})
    lab.drain()
    assert lab.warn and ("reach" in lab.message or "misses" in lab.message)
    assert not lab.queue


def test_a_primitive_request_uses_the_same_command_path(lab):
    _click_the_tip(lab, np.random.default_rng(0))
    cube = np.asarray(lab.scene.state().cubes["green_cube"], dtype=float)
    pixel = lab.scene.project(np.array([cube]), name="front", size=640)[0]
    lab.request({"primitive": {
        "action": "go",
        "object": [float(pixel[0]), float(pixel[1])],
    }})
    lab.drain()
    lab.settle(limit=20)
    assert lab.arg == {"action": "go",
                       "pixel": [int(round(pixel[0])), int(round(pixel[1]))]}
    assert not lab.warn


def test_a_push_destination_too_close_is_refused(lab):
    _click_the_tip(lab, np.random.default_rng(0))
    cube = np.asarray(lab.scene.state().cubes["red_cube"], dtype=float)
    pixel = lab.scene.project(np.array([cube]), name="front", size=640)[0]
    lab.click(*pixel, action="push")
    lab.click(*pixel, action="push")
    assert lab.warn
    assert "3 cm" in lab.message


def test_calibration_poses_are_reachable_above_the_bench(lab):
    """Every generated point and joint-space segment is a valid calibration pose."""
    for index, pose in enumerate(lab.poses):
        assert float(lab.tip(1.0, pose)[2]) >= calib_lab.Z_FLOOR
        lab.go(index)
        lab.settle()
        assert lab.settled(measured=True)
        assert lab.grip == lab.target_grip == 1.0
        assert float(np.abs(lab.scene.joints()[:5] - lab.q).max()) < 0.025
        if index == 0:
            continue
        start = np.asarray(lab.poses[index - 1])
        for fraction in np.linspace(0.0, 1.0, 11):
            joints = start + fraction * (np.asarray(pose) - start)
            tool, _ = calib_lab.tcp_pose(lab.arm, joints[:5])
            origins, _ = calib_lab.forward(lab.arm, joints[:5])
            assert float(tool[2]) >= calib_lab.TOOL_FLOOR
            assert float(lab.tip(1.0, joints)[2]) >= calib_lab.Z_FLOOR
            assert float(np.min(origins[-3:, 2])) >= calib_lab.LINK_FLOOR


def test_hidden_props_stay_frozen_and_return_exactly(lab):
    original = {name: qpos[:3].copy()
                for name, (_, _, _, qpos, _, _) in zip(lab.scene.cube_bodies,
                                                        lab.hidden_poses)}
    lab.hide_props()                       # repeated hide must not overwrite the saved pose
    lab.go(1)
    lab.settle()
    for _, _, dof, _, _, _ in lab.hidden_poses:
        assert np.array_equal(lab.scene.data.qvel[dof:dof + 6], np.zeros(6))
    lab.show_props()
    for name, point in original.items():
        assert np.array_equal(lab.scene.state().cubes[name], point)
    assert lab.hidden == [] and lab.hidden_poses == []


def test_undo_repeats_only_the_last_calibration_pose(lab):
    lab.settle()
    pixel = lab.scene.project(np.array([lab.tip()]), name="front", size=640)[0]
    lab.click(*pixel)
    assert len(lab.clicks) == 1 and lab.index == 1
    lab.undo()                             # also works while the next pose is moving
    assert len(lab.clicks) == 0 and len(lab.truth) == 0
    assert lab.index == 0 and lab.projection is None
    lab.settle()
    lab.click(*lab.scene.project(np.array([lab.tip()]), name="front", size=640)[0])
    assert len(lab.clicks) == 1


def test_the_model_marker_is_drawn_into_the_image():
    from PIL import Image
    image = Image.new("RGB", (200, 200), "white")
    calib_lab.draw_model_marker(image, (100, 100))
    assert image.getpixel((100, 100)) == (255, 45, 85)
    assert image.getpixel((100, 112)) == (255, 45, 85)


def test_the_page_exposes_the_model_answer_and_controls():
    assert 'id="modelstart"' in calib_lab.PAGE
    assert 'id="modelstop"' in calib_lab.PAGE
    assert 'id="modelanswer"' in calib_lab.PAGE
    assert 'id="modelpixel"' in calib_lab.PAGE
    assert 'id="modelmode"' in calib_lab.PAGE
    assert 'id="modelintent"' in calib_lab.PAGE
    assert "red marker = model pointed here" in calib_lab.PAGE
    assert "/model/start" in calib_lab.PAGE and "/model/stop" in calib_lab.PAGE


def test_point_mode_asks_the_trained_shape_and_no_state():
    conversation = calib_lab.point_messages("point to the red cube")
    system = conversation[0]["content"][0]["text"]
    task = conversation[1]["content"][1]["text"]
    assert '{"col":431,"row":319}' in system
    assert task == "Task: point to the red cube"
    assert "Joints" not in task and "Jaw closure" not in task


def test_a_retry_names_the_answer_that_failed():
    conversation = calib_lab.point_messages("grab the red cube", previous=(500, 370))
    text = conversation[1]["content"][1]["text"]
    assert text.startswith("Task: grab the red cube")
    assert "[500, 370]" in text
    assert "closed on nothing" in text


def test_the_lab_defaults_to_the_trained_pointing_adapter():
    lab = calib_lab.Lab(0)
    assert lab.model_mode == "point"
    assert lab.model_path == "styal/visual-pointing-lora-mix"
    assert lab.model_intent == "auto"


def test_the_lab_reports_where_each_cube_is_on_screen(lab):
    lab.show_props()
    cubes = lab.cube_pixels()
    assert {"red", "green", "blue", "yellow"} <= set(cubes)
    for point in cubes.values():
        assert len(point) == 2
        assert 0 <= point[0] < 640 and 0 <= point[1] < 640


def test_the_instruction_picks_the_action():
    assert calib_lab.intent_of("grab the red cube") == "pick"
    assert calib_lab.intent_of("pick up the blue cube") == "pick"
    assert calib_lab.intent_of("lift the green cube") == "pick"
    assert calib_lab.intent_of("touch the yellow cube") == "touch"
    assert calib_lab.intent_of("go to the box") == "go"
    assert calib_lab.intent_of("hover over the red cube") == "go"
    assert calib_lab.intent_of("push the red cube") == "push"
    assert calib_lab.intent_of("where is the green cube?") == "touch"


def test_a_pick_is_verified_by_where_the_tip_stopped(lab):
    lab.closed_pct, lab.contact_mm = 84.0, 7.0
    assert lab.verified("pick")[0] is True
    lab.closed_pct, lab.contact_mm = 78.0, 4.0
    assert lab.verified("pick")[0] is True
    lab.closed_pct, lab.contact_mm = 100.0, 173.0
    assert lab.verified("pick")[0] is False
    lab.closed_pct, lab.contact_mm = 91.0, 15.0
    assert lab.verified("pick")[0] is False
    lab.closed_pct, lab.contact_mm = 96.0, 5.0
    assert lab.verified("pick")[0] is False
    lab.closed_pct, lab.contact_mm = None, None
    assert lab.verified("pick")[0] is False


def test_a_touch_is_verified_against_the_contact_gate(lab):
    lab.contact_mm = 23.0
    assert lab.verified("touch")[0] is True
    lab.contact_mm = 44.0
    assert lab.verified("touch")[0] is False
    lab.contact_mm = None
    assert lab.verified("touch")[0] is False


def test_go_needs_no_verification(lab):
    assert lab.verified("go")[0] is True


def test_the_page_script_parses():
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = calib_lab.PAGE.split("<script>", 1)[1].split("</script>", 1)[0]
    path = Path("/tmp/calib_lab_page.js")
    path.write_text(script)
    result = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
    path.unlink(missing_ok=True)
    assert result.returncode == 0, result.stderr


def test_a_pixel_on_the_object_plane_round_trips(lab):
    import numpy as np
    import pytest

    if not lab.load():
        pytest.skip("no saved camera on this machine")
    lab.show_props()
    point = np.array([0.14, -0.10, 0.02])
    pixel = lab.scene.project(point[None], name="front", size=640)[0]
    back = lab.bench_point(float(pixel[0]), float(pixel[1]), 0.02)
    assert back is not None
    assert float(np.linalg.norm(back[:2] - point[:2])) < 0.005


def test_a_higher_plane_sits_nearer_the_camera(lab):
    import numpy as np
    import pytest

    if not lab.load():
        pytest.skip("no saved camera on this machine")
    lab.show_props()
    eye, _, _ = lab.scene.camera_frame("front")
    bench = lab.bench_point(320.0, 400.0)
    raised = lab.bench_point(320.0, 400.0, 0.02)
    assert bench is not None and raised is not None
    assert np.linalg.norm(raised - eye) < np.linalg.norm(bench - eye)
