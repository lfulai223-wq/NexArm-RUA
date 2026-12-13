import pytest
from contact_sim import simulate, settled_delta


def test_historical_lag():
    # 2026-11-14 log rows 103 to 107, command 2601 unchanged.
    seq=[2513,2523,2535,2543,2560]
    for i in range(3,len(seq)+1):
        assert settled_delta(2601,seq[:i]) is None
    assert settled_delta(2601,[2550]*3)==51


@pytest.mark.parametrize('stop', [2450,2500,2550,2570])
def test_contact_never_authorizes_motion(stop):
    r=simulate(stop_at=stop,seen=True)
    assert r['reason']=='contact_candidate'
    assert not r['lift_allowed'] and not r['real_motion_allowed']


def test_sweep_no_observed_object():
    for q in range(1198,2601):
        r=simulate(stop_at=q,seen=False)
        assert r['reason']!='contact_candidate'
        assert r['last']<=2600 and not r['lift_allowed']


@pytest.mark.parametrize('kw,reason', [
    ({'object_id':'medbox_a'},'keep_existing_policy'),
    ({'object_id':'n01'},'keep_existing_policy'),
    ({'ceiling':2791},'unsupported_simulation'),
    ({'interrupt':0},'interrupted'),
    ({'fault':8192},'bad_read'),
    ({'fault':2060},'unstable'),
    ({'stop_at':2000},'unexpected_obstruction'),
    ({'stop_at':2550},'needs_independent_check'),
    ({'stop_at':2550,'seen':False},'visual_mismatch'),
    ({'transient':66},'no_confirmed_contact'),
    ({'stop_at':2590},'no_confirmed_contact'),
    ({'lag':27,'seen':True},'unresolved_movement'),
])
def test_rejections(kw,reason):
    assert simulate(**kw)['reason']==reason
