from types import SimpleNamespace
import pytest
from nexarm_rt.backends.p2_launch import install_fakes
from n02_travel import Frame, assess, virtual_frames


def check(frames, seen=True, name="n02"):
    return assess(frames, object_id=name, between_fingers=seen)


@pytest.mark.parametrize("bias", [-6, 0, 5, 8])
def test_unknown_width(bias):
    for stop in range(2120, 2571):
        assert check(virtual_frames(stop, bias=bias)) == "contact_candidate"
    assert check(virtual_frames(None, bias=bias)) == "no_confirmed_contact"


@pytest.mark.parametrize("stop,reason", [(None, "no_confirmed_contact"),
    (2090, "early_obstruction"), (2222, "contact_candidate"),
    (2550, "contact_candidate"), (2590, "no_confirmed_contact")])
def test_fake_port(tmp_path, monkeypatch, stop, reason):
    # install_fakes patches process-wide camera and serial constructors.
    import cv2
    monkeypatch.setattr(cv2, "VideoCapture", cv2.VideoCapture)
    try:
        import serial
    except ImportError:
        pass
    else:
        monkeypatch.setattr(serial, "Serial", serial.Serial)

    def port(name, obstruction):
        robot = SimpleNamespace(time=SimpleNamespace())
        path = tmp_path / name
        path.mkdir()
        install_fakes(robot, path, None, None, grip_stop=obstruction)
        return robot.NexArmPort()

    ports = [port("empty", None), port("loaded", stop)]
    targets = []

    def frames():
        for f in virtual_frames(None):
            targets.append(f.target)
            bursts = []
            for p in ports:
                p.write_positions([2048]*5 + [f.target])
                bursts.append(tuple(p.read_positions().positions[5] for _ in range(4)))
            yield Frame(f.target, *bursts)

    assert check(frames()) == reason
    if reason == "contact_candidate":
        assert 16 <= targets[-1] - stop <= 25


def test_no_positive_without_evidence():
    for seen in (None, False):
        assert check(virtual_frames(2550), seen) == "unverified_obstruction"
    for obj in ("medbox_a", "n01", ""):
        assert check(virtual_frames(2550), name=obj) == "keep_existing_policy"
    assert check([]) == "incomplete"
    first = next(virtual_frames(None))
    assert check([first, first]) == "invalid_step"
    for series, reason in [((None,)*4, "invalid_read"), ((8192,)*4, "invalid_read"),
                           ((2050,)*4, "invalid_reference"),
                           ((2076,2081,2088,2095), "unsettled")]:
        assert check([Frame(2100, series, first.loaded)]) == reason


def test_noisy_sweep():
    from n02_travel import sensitivity
    result = sensitivity()
    assert result["empty"] == {"no_confirmed_contact": 1000}
    assert sum(result["stops"].values()) == 451
    assert result["stops"]["contact_candidate"] >= 430


def test_real_empty_endpoint_and_incomplete_reference():
    # Empty 2095 and demo median 2094 are a single comparison, not a sweep.
    frame = Frame(2100, (2081, 2095, 2095, 2095), (2094,)*4)
    assert check([frame]) == "incomplete"
    stalled_ref = Frame(2110, (2095,)*4, (2094,)*4)
    assert check([frame, stalled_ref]) == "invalid_reference"


def test_steady_creep_is_not_a_stop():
    def creeping():
        for i, f in enumerate(virtual_frames(None)):
            yield Frame(f.target, f.empty, (2095 + 6*i,)*4)
    assert check(creeping()) == "unresolved_motion"
