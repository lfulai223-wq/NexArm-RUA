import pytest
from geometry import analyze


def synthetic():
    rows = []
    for cycle in range(3):
        for d in ("closing", "opening"):
            for i in range(5):
                j = i if d == "closing" else 4-i
                rows.append(dict(session=str(cycle), hardware_id="fixture", pose="fixed",
                                 contact_band="tip", phase="stable", object_id="empty",
                                 occluded="no", view_registered="yes", direction=d,
                                 timestamp=1+len(rows), wrist_frame=str(len(rows)),
                                 sent_6=100+10*j, feedback_6=100+10*j,
                                 gap_mm=20-j+cycle+(d == "opening"), gap_uncertainty_mm=.5))
    return rows


def test_separate_directions():
    report = analyze(synthetic())
    assert report["max_direction_difference_mm"] == 1
    assert report["opening"]["max_repeat_range_mm"] == 2
    assert report["closing"]["max_held_out_error_mm"] == 1.5


def test_no_extrapolation():
    rows = synthetic()
    rows[0]["feedback_6"] = 102
    assert analyze(rows)["feedback_grid"][0] == 102


@pytest.mark.parametrize("change", [
    dict(hardware_id="different"), dict(object_id="box"), dict(occluded="yes"),
    dict(gap_mm="nan"), dict(gap_uncertainty_mm=0), dict(feedback_6=8192),
    dict(timestamp=2), dict(gap_mm=1), dict(feedback_6=110), dict(view_registered="no")])
def test_reject(change):
    rows = synthetic()
    rows[0].update(change)
    with pytest.raises(ValueError):
        analyze(rows)


def test_missing():
    for rows in ([], synthetic()[:-1]):
        with pytest.raises(ValueError):
            analyze(rows)
