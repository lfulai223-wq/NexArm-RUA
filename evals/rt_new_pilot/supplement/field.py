"""Read the supplemental static image manifest, verify hashes, report candidates."""
import hashlib
import json
import cv2
import numpy as np
import yaml
from nexarm_rt import register, verify
from pose import pad_axis
from replay import OUT, ORIG, LIB, review_frame


def run():
    scene=yaml.safe_load((LIB/'scenes/desk_v1/scene.yaml').read_text())
    od=ORIG/'N01/libraries/objects/n01'
    with np.load(od/'appearance.npz') as f:
        bottle=dict(f)
    length=json.loads((LIB/'objects/n02/registration.json').read_text())['photos'][0]['length']
    labels=json.loads((OUT/'labels.json').read_text())
    bg=cv2.imread(str(OUT/labels['empty'][0]))
    results={}
    for label,names in labels.items():
        for name in names:
            p=OUT/name
            meta=json.loads(p.with_suffix('.json').read_text())
            if hashlib.sha256(p.read_bytes()).hexdigest()!=meta['sha256'] or meta['camera_check']['status']!='ok':
                raise ValueError(name)
            frame=cv2.imread(str(p))
            affine=np.array(meta['affine'])
            row={'label':label,'n02_start':review_frame(frame,bg,length)}
            inv=cv2.invertAffineTransform(affine)
            poly=np.asarray(scene['regions']['pad']['polygon_px'])@inv[:,:2].T+inv[:,2]
            row['axis_check']=pad_axis(frame,bg,poly,scene['cameras']['stand']['vertical_vp_px'])
            for region in ('start','pad'):
                bounds=scene['regions'][region]['bounds_px']
                roi=np.array(register.padded_box(bounds))
                fp=register.locate(frame,bg,bottle,roi=roi@inv[:,:2].T+inv[:,2],region=region)
                if not fp:
                    continue
                x,y=affine@np.array([*fp['center'],1])
                if not register.in_bounds([x,y],bounds):
                    continue
                vector=affine[:,:2]@np.array([np.cos(np.deg2rad(fp['angle'])),np.sin(np.deg2rad(fp['angle']))])
                pose=dict(x=float(x),y=float(y),yaw=float(np.rad2deg(np.arctan2(*vector[::-1]))))
                hit=dict(score=fp['hist_score'],pose=fp['pose'],center_ref=pose,area=fp['area'])
                if region=='pad':
                    hit['center_error']=verify.deviation(pose,scene['slots']['pad_1']['pose_px'],scene['regions']['pad']['mm_per_px'])
                row['n01_'+region]=hit
            results[name]=row
            print(name,label,row['n02_start']['status'],[(k,v['score'],v.get('center_error',{}).get('across_mm')) for k,v in row.items() if k.startswith('n01_')])
    (OUT/'field.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    run()
