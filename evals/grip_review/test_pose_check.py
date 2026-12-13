import numpy as np
from pose_check import pair, width


def test_bright_gap():
    image = np.full((480,640),30,dtype=np.uint8)
    assert width(image) is None
    image[:,200:490] = 215
    assert width(image) == 290
    image[414:440,485:510] = 215
    assert width(image) is None


def test_pair():
    times = np.arange(60)*.02
    positions = np.tile([1800,1800,1500,2200,2100,1200],(60,1))
    positions[30:,1] -= 110
    positions[30:,3] -= 100
    positions[55:,5] = 1400
    rows = np.column_stack((times,positions))
    high,low = pair(rows)
    assert high[2] > low[2] and high[6] == low[6]
    rows[:30,6] = 1190
    assert pair(rows) is None
