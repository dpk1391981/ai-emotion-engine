"""Eye movement: looking away, looking down, and eye contact again."""

from app.perception.vision.gestures import GazeDetector

REST = {"eyeLookOutLeft": 0.0, "eyeLookInLeft": 0.0, "eyeLookOutRight": 0.0, "eyeLookInRight": 0.0,
        "eyeLookUpLeft": 0.0, "eyeLookUpRight": 0.0, "eyeLookDownLeft": 0.1, "eyeLookDownRight": 0.1}
SIDE = {**REST, "eyeLookOutLeft": 0.8, "eyeLookInRight": 0.8}  # eyes turned to their left
DOWN = {**REST, "eyeLookDownLeft": 0.8, "eyeLookDownRight": 0.8}


def feed(d, bs, seconds, t0, yaw=0.0, pitch=-12.0, hz=15):
    names = []
    for i in range(int(seconds * hz)):
        names += [e.name for e in d.update(bs, yaw, pitch, t0 + i * 1000 / hz)]
    return names, t0 + seconds * 1000


def test_looking_at_the_screen_is_quiet_even_with_an_off_centre_camera():
    d = GazeDetector()
    names, _ = feed(d, REST, 20, 0, yaw=14.0, pitch=-18.0)  # camera above and to one side
    assert names == []


def test_looking_away_and_back():
    d = GazeDetector()
    _, t = feed(d, REST, 3, 0)
    names, t = feed(d, SIDE, 2.5, t)
    assert names == ["look_away"]
    names, _ = feed(d, REST, 1, t)
    assert names == ["eye_contact"]


def test_a_quick_glance_is_not_looking_away():
    d = GazeDetector()
    _, t = feed(d, REST, 3, 0)
    names, t = feed(d, SIDE, 0.6, t)
    names2, _ = feed(d, REST, 1, t)
    assert names == [] and names2 == []


def test_looking_down_for_a_while():
    d = GazeDetector()
    _, t = feed(d, REST, 3, 0)
    names, _ = feed(d, DOWN, 3.5, t)
    assert names == ["look_down"]


def test_head_turn_counts_as_looking_away():
    d = GazeDetector()
    _, t = feed(d, REST, 3, 0)
    names, _ = feed(d, REST, 2.5, t, yaw=35.0)
    assert names == ["look_away"]
