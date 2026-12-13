"""N02: compare the original failed demo with one unloaded run at park."""
import json
from statistics import median
import cv2
import numpy as np
from contact_sim import ROOT, OUT

IMG = ROOT/'runs/capture/20261213/img'


def spans(image):
    # Same fixed strip as P0, restricted to the bright interior visible in both images.
    result={}
    for threshold in (90,120,150):
        widths=[]
        for row in image[420:439]:
            left=np.flatnonzero(row[266:306]>=threshold)
            right=np.flatnonzero(row[395:431]>=threshold)
            if left.size and right.size:
                widths.append(int(395+right[-1] - (266+left[0])+1))
        if len(widths)<15:
            raise ValueError('insufficient edge contrast')
        result[threshold]=median(widths)
    return result


def pairs(path):
    lines=[line.split() for line in path.read_text().splitlines()]
    return [(int(a[-1]),int(b[-1]),round((float(b[0])-float(a[0]))*1000,1))
            for a,b in zip(lines,lines[1:]) if a[1]=='w' and b[1]=='r']


def run():
    p=OUT/'empty_once'
    rows=pairs(p/'rtgrip.txt')
    steps=rows[1:-1]
    if not all(1190<=c<=2100 for c,_,_ in rows) or rows[-1][0]!=2100:
        raise ValueError('unexpected test regime')
    lag=[c-q for c,q,_ in steps]
    demo=[q for c,q,_ in pairs(IMG.parent/'demo_n02_043325.joints.txt') if c==2100]
    before,after=[json.loads((OUT/f'{stamp}_observation.json').read_text())
                  for stamp in ('171958','172055')]
    report=dict(steps=len(steps),moving_lag=[min(lag),median(lag),max(lag)],
                first_2100=steps[-1],settled_2100=rows[-1],
                demo_n=len(demo),demo_median=median(demo),
                pre_open=before['after'],post_open=after['after'],
                empty_px=spans(cv2.imread(str(p/'closed.png'),0)),
                unsynced_demo_px=spans(cv2.imread(str(IMG/'142851_n02_gap_wrist.png'),0)))
    print(report)
    (OUT/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    run()
