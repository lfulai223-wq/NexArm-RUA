"""Run rtgrip through the existing P2 fake port only, plus synthetic sensitivity checks."""
from collections import Counter
import json
import os
from tempfile import TemporaryDirectory
from unittest.mock import patch

from nexarm_rt import library
from nexarm_rt.backends.p2 import P2Backend
from contact_sim import OUT, simulate


def baseline(stop):
    env = {k:v for k,v in os.environ.items()
           if not k.startswith('RT_') and k!='AGENT_JOINT_LOG'}
    env['RT_BACKEND']='p2fake'
    if stop is not None:
        env['RT_P2_FAKE_GRIP_STOP']=str(stop)
    with TemporaryDirectory() as name, patch.dict(os.environ,env,clear=True):
        from pathlib import Path
        backend=P2Backend(Path(name),library.scene('desk_v1'),fake=True)
        if not backend.fake or backend.real:
            raise RuntimeError('fake backend required')
        result=backend._cmd('rtgrip')
        if result.get('ok') is not True:
            raise RuntimeError(result)
        return result


def run():
    original={str(x):baseline(x) for x in (1800,2094,2550,None)}
    sensitivity={}
    for lag in (0,4,8,12,20,24,26):
        results=[simulate(stop_at=q,seen=True,lag=lag) for q in range(2450,2571)]
        sensitivity[str(lag)]=dict(Counter(r['reason'] for r in results))
    report=dict(stock_fake=original,synthetic_by_lag=sensitivity)
    OUT.mkdir(exist_ok=True)
    (OUT/'backend_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:(v['command'],v['gripper'],v['holding']) for k,v in original.items()})
    print(sensitivity)


if __name__=='__main__':
    run()
