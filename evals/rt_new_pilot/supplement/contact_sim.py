"""Isolated N02 simulation. No serial, no hardware backend, no saved actuator profile."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'runs/n02_travel_20261213'


def settled_delta(target, readings):
    """Return residual only after three consecutive valid, steady readings."""
    if len(readings)<3 or any(type(x) is not int or not 0<=x<=4095 for x in readings):
        return None
    tail=readings[-3:]
    if max(tail)-min(tail)>5:
        return None
    return target-median(tail)


def history(path):
    with path.open() as f:
        rows = [(int(r['cmd_6']), int(r['follower_6'])) for r in csv.DictReader(f)]
    # Stable requested positions only. Retain unusual responses.
    plateau = [(x,y) for i,(x,y) in enumerate(rows) if i>=10 and 2450<=x<=2700
               and max(abs(v-x) for v,w in rows[i-10:i])<=4]
    errors = [x-y for x,y in plateau]
    large=[rows[i-2:i+1] for i,(x,y) in enumerate(rows) if i>=10 and 2450<=x<=2700
           and max(abs(v-x) for v,w in rows[i-10:i])<=4 and x-y>25]
    rejected=sum(settled_delta(group[-1][0],[v for _,v in group]) is None for group in large)
    return dict(large_residuals=len(large),unsettled=rejected,samples=len(plateau),command_range=[min(x for x,y in plateau),
                max(x for x,y in plateau)],median_error=median(errors),
                error_range=[min(errors),max(errors)])


def simulate(*, stop_at=None, object_id='n02', ceiling=2600, onset=(2450,2570),
             lag=4, transient=0, fault=None, interrupt=None, seen=None):
    """Virtual counts. Compare evidence of contact without inferring secure hold."""
    if object_id!='n02':
        return dict(reason='keep_existing_policy')
    if not (1198<onset[0]<onset[1]<ceiling<=2600):
        return dict(reason='unsupported_simulation')
    q=1198
    peak=0
    rows=[]

    def result(reason):
        return dict(reason=reason, peak=peak, last=q, samples=len(rows),
                    lift_allowed=False, real_motion_allowed=False)

    # Virtual actuator relaxes after each increment. A stalled finger and an
    # object can be identical in position data. Never approve lifting here.
    while q<ceiling:
        if interrupt is not None and len(rows)>=interrupt:
            return result('interrupted')
        target=min(q+10,ceiling)
        settled=min(target-lag, stop_at if stop_at is not None else target)
        readings=[settled-transient,settled,settled,settled]
        if fault is not None and q>=2100:
            readings[2]=fault
        if any(type(v) is not int or not 0<=v<=4095 for v in readings):
            return result('bad_read')
        if abs(readings[-1]-(rows[-1][-1] if rows else 1198))>30:
            return result('jump')
        delta=settled_delta(target,readings)
        if delta is None:
            return result('unstable')
        q=target
        rows.append(readings)
        peak=max(peak,delta)
        if delta>35:
            return result('excess_lag')
        if delta>25:
            if len(rows)<3 or abs(rows[-3][-1]-settled)>5:
                return result('unresolved_movement')
            if not onset[0]<=settled<=onset[1]:
                return result('unexpected_obstruction')
            if seen is False:
                return result('visual_mismatch')
            return result('contact_candidate' if seen is True else 'needs_independent_check')
    return result('no_confirmed_contact')


def run():
    OUT.mkdir(exist_ok=True)
    cases={'empty':{},'normal_lag':{'transient':60},
           'early_stop':{'stop_at':2000},'near_limit':{'stop_at':2590},
           'bad_read':{'fault':8192},'stop':{'interrupt':50},
           'blocked_view':{'stop_at':2550},'no_object':{'stop_at':2550,'seen':False}}
    cases.update({f'virtual_{q}':dict(stop_at=q,seen=True) for q in (2450,2500,2550,2570)})
    logs=ROOT.parent/'nexarm-teleop-latency/results/logs'
    hist={name:history(logs/name) for name in
          ('teleop_20261113_052746.csv','teleop_20261114_052008.csv')}
    report=dict(historical=hist,simulation={k:simulate(**v) for k,v in cases.items()})
    (OUT/'contact_sim.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v['reason'] for k,v in report['simulation'].items()})


if __name__=='__main__':
    run()
