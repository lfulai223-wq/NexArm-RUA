import numpy as np
import pytest
from replay import review_frame
from travel import review_travel


@pytest.mark.parametrize('updates,expected',[
    ({},'travel_cap_binding'),
    ({'mode':'width','object_cap':1660,'peak':1660,'feedback':1648},'object_cap_binding'),
    ({'mode':'width'},'missing_object_cap'),
    ({'object_cap':1660},'review_cap_violation'),
    ({'peak':1700,'feedback':1660},'review_following_lag'),
    ({'feedback':8192},'invalid'),
    ({'visible_gap':False},'missing_geometry'),
    ({'visible_gap':False,'width_mm':5,'calibrated_min_gap_mm':6},'insufficient_travel_margin'),
])
def test_travel(updates,expected):
    case=dict(mode='force',peak=2100,feedback=2094,travel_cap=2100,lead=40,visible_gap=True)
    assert review_travel(**(case|updates))==expected


def test_thin():
    empty=np.zeros((360,640,3),np.uint8)
    img=empty.copy()
    assert review_frame(img,empty,190)['status']=='missing'
    img[210:215,240:430]=180
    assert review_frame(img,empty,190)['status']=='candidate'
    img[240:245,240:430]=180
    assert review_frame(img,empty,190)['status']=='ambiguous'


def test_pad_axis_is_only_a_veto():
    from pose import pad_axis
    empty=np.zeros((360,640,3),np.uint8)
    img=empty.copy()
    polygon=[[300,40],[500,40],[500,160],[300,160]]
    def check():
        return pad_axis(img,empty,polygon,[400,449])['status']
    assert check()=='unresolved'
    img[85:115,395:405]=180
    assert check()=='upright_possible'
    img[:]=0
    img[95:105,385:415]=180
    assert check()=='incompatible_with_upright'
    img[110:140,440:450]=180
    assert check()=='unresolved'


def test_feasibility_preserves_both_caps():
    from travel import feasible_gaps
    params=dict(width=(6,6.1),compression=(.1,.5),measured=[('a',100,9,.1),('a',150,5.75,.1)],
                travel_cap=160,object_cap=155,lead=5,generation='a')
    def run(**override):
        return feasible_gaps(**(params|override))['status']
    assert run()=='offline_review_only'
    assert run(object_cap=140)=='no_validated_gap'
    assert run(travel_cap=130)=='no_validated_gap'
    assert run(measured=[])=='missing_or_invalid_evidence'
    assert run(width=(6,8))=='no_compression_margin'
    assert run(measured=[('a',150,5.75,.3)])=='no_validated_gap'
    assert run(generation='b')=='invalid_calibration'
    assert run(measured=[('a',150,float('nan'),.1)])=='invalid_calibration'
