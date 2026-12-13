"""Replay the N01 isolated template on start/pad images. This is not pose verification."""
import json
import cv2
import numpy as np
import yaml
from nexarm_rt import register
from replay import CAP,ORIG,OUT


def run():
    root=ORIG/'N01/libraries'
    scene=root/'scenes/desk_v1'
    regions=yaml.safe_load((scene/'scene.yaml').read_text())['regions']
    with np.load(root/'objects/n01/appearance.npz') as f:
        app=dict(f)
    results={}
    for region in ('start','pad'):
        roi=register.padded_box(regions[region]['bounds_px'])
        empty=cv2.imread(str(scene/f'empty_{region}.png'))
        results[region]={}
        for f in sorted((CAP/'img').glob('04*.png')):
            if 'blobs' in f.name or 'grip_review' in f.name:
                continue
            match=register.locate(cv2.imread(str(f)),empty,app,region=region,roi=roi)
            if match and not register.in_bounds(match['center'],regions[region]['bounds_px']):
                match=None
            results[region][f.name]=None if not match else {
                k:match[k] for k in ('center','angle','area','pose','hist_score')}
        print(region, [name for name,v in results[region].items() if v])
    OUT.mkdir(exist_ok=True)
    (OUT/'n01_replay.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    run()
