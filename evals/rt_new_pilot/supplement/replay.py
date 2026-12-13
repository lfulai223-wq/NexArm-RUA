"""N02 diagnostics on recorded images only. No actuator imports."""
import json
from pathlib import Path
from statistics import median
import cv2
import numpy as np
from nexarm_rt import register, demo
from travel import review_travel

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT/'runs'
ORIG = RUNS/'rt_new_20261213'
CAP = RUNS/'capture/20261213'
OUT = RUNS/'rt_new_supplement_20261213'
LIB = ORIG/'N02/libraries'
EMPTY = LIB/'scenes/desk_v1/empty_start.png'


def thin_candidates(img, empty, length):
    """Full-frame extraction before checking center. Coordinates in source pixels."""
    if img.shape != empty.shape or img.shape != (360,640,3):
        raise ValueError('unexpected frame geometry')
    a,b = (cv2.GaussianBlur(x,(5,5),0) for x in (img,empty))
    mask = (cv2.absdiff(a,b).max(2)>register.DIFF_T).astype(np.uint8)
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    result = []
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        (x,y),(w,h),angle = cv2.minAreaRect(c)
        if w<h:
            w,h,angle = h,w,angle+90
        if not (0.85*length<=w<=1.15*length and 2<=h<=14 and w>=15*h):
            continue
        if not (cv2.contourArea(c)>=150 and cv2.contourArea(c)>=.24*w*h):
            continue
        if not (226<=x<=389 and 133<=y<=276):
            continue
        if np.any(c.min(axis=0)<=0) or np.any(c.max(axis=0)>=[639,359]):
            continue
        result.append(dict(x=round(x,1),y=round(y,1),length=round(w,1),
                           width=round(h,1),angle=round((angle+90)%180-90,1)))
    return result


def review_frame(img, empty, length):
    found = thin_candidates(img,empty,length)
    return dict(status='candidate' if len(found)==1 else 'ambiguous' if found else 'missing',
                candidates=found)


def travel():
    # Empirical evidence about the failed manual demonstration only.
    rows = [r.split() for r in (CAP/'demo_n02_043325.joints.txt').read_text().splitlines()]
    cap = max(int(r[-1]) for r in rows if r[1]=='w')
    q = [int(b[-1]) for a,b in zip(rows,rows[1:])
         if a[1]=='w' and int(a[-1])==cap and b[1]=='r']
    endpoints = []
    for stamp in ('163408','164314'):
        info = json.loads((RUNS/f'p0_grip_20261213/{stamp}_observation.json').read_text())
        endpoints.append(median(r[2][-1] for r in info['rows']))
    wide,shut = endpoints
    if not q or not wide<median(q)<shut:
        raise ValueError('unusable trace')
    summary = demo.summarise(CAP/'demo_n02_043325.joints.txt')
    constraint = review_travel(mode='force',peak=cap,feedback=median(q),travel_cap=2100,
                               lead=40,visible_gap=True)
    return dict(summary=summary,constraint=constraint,observed_peak_write=cap,paired_reads=len(q),median_feedback=median(q),
                observed_endpoints=endpoints,rough_gap_mm=round(50*(shut-median(q))/(shut-wide),1),
                contact='operator_reported_gap',decision='no_repeat_at_saturation' if constraint=='travel_cap_binding' else 'review')


def run():
    length = json.loads((LIB/'objects/n02/registration.json').read_text())['photos'][0]['length']
    empty = cv2.imread(str(EMPTY))
    groups = {}
    for path in sorted((CAP/'img').glob('04*.png')):
        if 'blobs' in path.name or 'grip_review' in path.name:
            continue
        group = 'start_n02' if 'n02' in path.name and 'pad' not in path.name else 'negative'
        groups.setdefault(group,{})[path.name] = review_frame(cv2.imread(str(path)),empty,length)
    groups['occluded']={}
    for path in [CAP/'img/043519_n02_grip_review.png',OUT/'170316_810372_front.png']:
        if path.exists():
            groups['occluded'][path.name]=review_frame(cv2.imread(str(path)),empty,length)
    OUT.mkdir(exist_ok=True)
    result = dict(travel=travel(),reference_length=length,groups=groups)
    (OUT/'replay.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['travel'])
    for k,items in groups.items():
        print(k,len(items),sum(r['status']=='candidate' for r in items.values()))


if __name__=='__main__':
    run()
