"""Pinned read-only analysis. Never starts a compute resource or writes R2."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median

KEY='projects/ocamo/sparse-geometric-response/selection-v1/pilot/sgr-v1-72-b3126ed-01/real/offline.json'
DIGEST='01926dfe31c6c39fc4e0607c1e3acde65f24c9ca88c4997eb2419e7039f957ff'
SIZE=24460
def read(path=None):
    if path:
        raw=Path(path).read_bytes()
    else:
        import boto3
        from botocore.config import Config
        client=boto3.Session(profile_name='r2-ocamo').client('s3',
            endpoint_url=os.environ['OCAMO_ENDPOINT'],region_name='auto',
            config=Config(signature_version='s3v4',s3={'addressing_style':'path'}))
        with client.get_object(Bucket='ocamo-research',Key=KEY)['Body'] as f:
            raw=f.read(SIZE+1)
    if len(raw)!=SIZE or hashlib.sha256(raw).hexdigest()!=DIGEST:
        raise ValueError('wrong private offline.json')
    return json.loads(raw)

def diff(a,b):
    return None if a is None or b is None else a-b
def stats(x):
    v=[a for a in x if a is not None]
    return dict(n=len(v),median=median(v) if v else None,values=x)
def analyze(data):
    names=['G']+[f'{r:g}{s:+d}{a}' for r in (.01,.5,2,5) for a in 'xyz' for s in (1,-1)]+['blind_competitor']
    rows=data['rows']
    if not data['competitor'] or [z['center'] for z in rows]!=names:
        raise ValueError('unexpected center list')
    out={}
    for i,z in enumerate(rows):
        vs=z.get('variants',{})
        if z['status']!='lp_ok' or set(vs)!=({'strict','relaxed'} if i<7 else {'strict'}):
            raise ValueError('incomplete pairing')
        r=out[names[i]]={}
        for name,v in vs.items():
            if not v['accepted'] or v['held_pairs']!=64 or max(v['r_prim'],v['violation'])>2e-7:
                raise ValueError('invalid accepted solve')
            m=v['G_minus_Z']
            r[name]=dict(equal_margin=z['equal_G_minus_Z'],weighted_margin=m,
                margin_change=m-z['equal_G_minus_Z'],lp=z['gamma_lp'],qp=v['gamma_qp'],
                scaled_curve_floor=v['gamma_qp']*z['curve_scale'],min_sides=v['min_sides'],
                min_curve=v['min_curve'],max_abs_slope=v['max_abs_slope'],
                held_wins=v['held_positive_pairs'],held_change=v['held_positive_pairs']-64*z['equal_two_sided'],
                rms_uniform=v['rms_uniform'],rms_to_own_G=v['rms_to_G'],e=v['selected_error_deg'],
                error_cost=diff(v['selected_error_deg'],out['G'][name]['e']) if i else (0 if v['selected_error_deg'] is not None else None),
                winner_changed=(v['selected_h']!=rows[0]['variants'][name]['selected_h']
                    if v['selected_h'] is not None and rows[0]['variants'][name]['selected_h'] is not None else None))
    groups={}
    for group,j,n in [('GT',0,1),('0.01',1,6),('0.5',7,6),('2',13,6),('5',19,6),('competitor',25,1)]:
        a=[out[k]['strict'] for k in names[j:j+n]]
        s=groups[group]={k:stats([z[k] for z in a]) for k in
            ['lp','qp','scaled_curve_floor','weighted_margin','margin_change','held_wins','held_change','rms_to_own_G','e','error_cost']}
        s['n']=len(a)
        s['all_directions_positive_by_radius']=[sum(z['min_sides'][k]>0 for z in a) for k in range(3)]
        if j:
            s['sign_counts']={}
            for eps in [0.,1e-9,1e-6]:
                def sign(x):
                    return 1 if x>eps else -1 if x < -eps else 0
                pairs=[(sign(z['equal_margin']),sign(z['weighted_margin'])) for z in a]
                s['sign_counts'][str(eps)]=dict(gt_to_center=pairs.count((1,-1)),center_to_gt=pairs.count((-1,1)),
                    center_retained=pairs.count((-1,-1)),gt_retained=pairs.count((1,1)),ties=sum(0 in p for p in pairs))
    paired={k:stats([diff(out[x]['relaxed'][k],out[x]['strict'][k]) for x in names[1:7]])
            for k in ('rms_to_own_G','rms_uniform','held_wins','e','error_cost')}
    return dict(scope='One frame, engineering directions, no T2 or cross-scene inference',
                angles='degrees',margin='S(G)-S(Z) per point, negative favors designated Z',
                paired_shift_relaxed_minus_strict=paired,strict_by_center=groups,private_rows=out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--file',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    x=analyze(read(a.file))
    x['input_sha256']=DIGEST
    b=json.dumps(x,indent=2,allow_nan=False).encode()
    with os.fdopen(os.open(a.out,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as f:
        f.write(b)
    print('Verified 26 centers and 7 pairs, private report SHA256',hashlib.sha256(b).hexdigest())
