"""Offline paired pose check near the historical open setting. Pixels only."""
import csv
from pathlib import Path
import numpy as np
import cv2
from p0 import Frames, ROOT, OUT


def width(im):
    # Inner pad silhouettes on bright background. Reject ambiguous/dark gaps.
    a = im[414:449].astype(float)
    edges = []
    for start, sign in ((180,1),(470,-1)):
        roi = a[:,start:start+40]
        diff = sign * (roi[:,4:] - roi[:,:-4])
        x = diff.argmax(axis=1)
        good = (diff.max(axis=1)>85) & (x>2) & (x<33)
        if good.sum()<25:
            return None
        edges.append(np.where(good,x+start+2,np.nan))
    span = edges[1]-edges[0]
    if np.isfinite(span).sum()<22 or np.nanstd(span)>6:
        return None
    return float(np.nanmedian(span))


def pair(rows):
    # Pick the final steady low pose before closing, and closest previous
    # steady higher pose with comparable base, wrist roll and open reading.
    for i in range(5,len(rows)):
        if rows[i,6] > 1300:
            break
    else:
        return None
    steady = []
    for j in range(3,i-3):
        w = rows[j-3:j+4]
        if (w[-1,0]-w[0,0] <= .25 and np.ptp(w[:,1:],axis=0).max()<=5
                and abs(rows[j,6]-1198)<=8):
            steady.append(rows[j])
    if not steady:
        return None
    low = steady[-1]
    for high in reversed(steady):
        delta = high-low
        if (60<=delta[2]<=170 and 60<=delta[4]<=180 and abs(delta[1])<=30
                and abs(delta[5])<=25 and abs(delta[6])<=5 and -5<delta[0]<-.4):
            return high,low


def run():
    result = []
    base = ROOT.parent/'nexarm-imitation/data/pad_script_raw'
    for f in sorted(base.glob('ep_*/joints.txt')):
        rows = np.array([[float(t),*map(int,q)] for t,k,*q in
                         map(str.split,f.read_text().splitlines()) if k=='r'])
        points = pair(rows)
        if points is None:
            continue
        with (f.parent/'wrist.pkl').open('rb') as stream:
            frames = Frames(stream).load()
        entry = [f.parent.name]
        for row in points:
            idx = min(range(len(frames)),key=lambda i:abs(frames[i][0]-row[0]))
            t,buf = frames[idx]
            lag = round(1000*(t-row[0]),2)
            w = width(cv2.imdecode(np.frombuffer(buf,np.uint8),0)) if abs(lag)<=30 else None
            entry.extend([idx,lag,int(row[6]),w])
        result.append(entry)
    with (OUT/'pose_check.csv').open('w') as out:
        writer = csv.writer(out)
        writer.writerow(['episode']+[d+'_'+k for d in ('high','low')
                                     for k in ('idx','lag_ms','q6','px')])
        writer.writerows(result)
    ok = [r for r in result if r[4] is not None and r[8] is not None]
    print('paired',len(result),'visible',len(ok))
    if ok:
        diff = np.array([abs(r[4]-r[8]) for r in ok])
        print('absolute pixel difference median/p90/max',np.percentile(diff,[50,90,100]))
        print('worst',ok[diff.argmax()])
        print('sample',ok[:2])


if __name__=='__main__':
    run()
