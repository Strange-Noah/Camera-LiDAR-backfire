"""Trusted-side fit-only task compiler. Labels stay here."""
import numpy as np
import json
from scipy.spatial.transform import Rotation
from cloudio import digest,enc,ensure
from prepare_v import CAM
from pathlib import Path
P0='v01-p0-1228a'
FRONT='v01-front-1228a'
FILES=['features.py','frontjob.py','cloudio.py','engine.py','tally.cpp','propose.py','bench.py','qa.py']
def verify(c,tag):
    p=c.ref(tag);res=c.receipt(tag)
    keys={a['Key'][len(p):]:a['Size'] for a in c.s.list_objects_v2(Bucket=c.B,Prefix=p)['Contents']}
    ensure('temporary.grant' not in keys,'active grant')
    ensure(len(res['reports'])==len(res['proof'])==84,'incomplete')
    ensure(digest(c.get(p+'spec.json'))==res['spec'],'receipt spec')
    for a in res['reports']:
        j=a['j']
        ensure(a['sha256']==res['proof'][str(j)],'independent digest')
        ensure(a['bytes']==keys['episodes/%03d.parquet'%j],'size')
        ensure(a['recheck']['states']==280 and len(a['counts'])==40,'states')
    ensure(set(range(84))==set(a['j'] for a in res['reports']),'ids')
    print(tag,'verified',len(res['reports']),sum(x['bytes'] for x in res['reports']),round(res['wall'],2))
    return res
def plan(data,i):
    rec=data['selected'][i]
    ensure(data['different_logs'] and len(rec['packets'])==40,'scene')
    cfg=json.loads(Path(__file__).with_name('config.json').read_text())['design']
    out={}
    for k,name in enumerate(CAM):
        ensure(name==cfg['camera_channels'][k],'channel')
        X=np.array(rec['poses'][name])
        p=[a[k] for a in rec['packets']]
        groups=[np.array(rec['Q'][name]),np.eye(3)]+[Rotation.from_rotvec(ax*s,degrees=True).as_matrix()
            for size in (.5,5.) for ax in np.eye(3) for s in (size,-size)]
        order=sorted(range(14),key=lambda j:digest(enc([rec['id'],k,j])))
        for idx,j in enumerate(order):
            Q=groups[j];Y=X.copy();Y[:3]=Q.T@X[:3]
            ensure(np.max(abs(Q@Y[:3]-X[:3]))<1.e-8,'injection chain')
            ensure(np.max(abs(Y[:3,:3].T@Y[:3,3]-X[:3,:3].T@X[:3,3]))<1.e-8,'optical center')
            out[14*k+idx]=(name,cfg['events'][j],dict(packet=p,X=Y.tolist()))
    return out
def compile_tasks(c,tag,i):
    ensure(i in (0,1) and tag==f'v01-cpu{i}-1228a','scope')
    if i==1:verify(c,'v01-cpu0-1228a')
    data=c.receipt(P0);f=c.receipt(FRONT)
    ensure(len(f['shards'][i])==7 and all(len(row['counts'])==40 for row in f['shards'][i]),'front coverage')
    inputs=[c.sign(c.ref(FRONT)+'front/%d/%d.npz.zst'%(i,k),sha=o['blob']['sha256']) for k,o in enumerate(f['shards'][i])]
    tasks=[]
    for j,(_,_,anchor) in plan(data,i).items():
        tasks.append(dict(j=j,inputs=[inputs[6],inputs[j//14]],anchor=anchor,full=(j%14==0),
            out=c.out('episodes/%03d.parquet'%j),journal=c.out('journal/%03d.json'%j)))
    return dict(tasks=tasks,versions=f['version'],mode='press')
