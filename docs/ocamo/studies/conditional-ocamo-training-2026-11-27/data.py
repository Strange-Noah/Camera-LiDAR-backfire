"""Frozen scene-split feature view of the accepted F2–F4 archive."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
ORACLE=ROOT.parent/'conditional-ocamo-constraint-oracle-2026-11-26'
GATE=ROOT.parent/'conditional-ocamo-global-gate-2026-11-27'
ARCH=ORACLE/'cache/archive/nuScenes'
CACHE=ROOT/'cache/train'
FC=json.loads((ORACLE/'frozen.json').read_bytes())
PROBES=json.loads((ORACLE/'directions.json').read_bytes())
RAD=np.deg2rad(FC['radii_deg'])
CON=[FC['radii_deg'].index(r) for r in FC['construction_radii_deg']]
ROW=6; A=26
LENGTHS=(5,10,20,40)
SEED=20261127
CAP=4


def read(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def save(path,x):
    p=path.with_name(path.name+'.part')
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
    p.replace(path)


def split():
    dev=[s for k,v in FC['nuScenes_partition'].items() if k!='independent' for s in v]
    rule=lambda s:hashlib.sha256(('conditional-training-v1:'+s).encode()).hexdigest()
    dev=sorted(dev,key=rule)
    return {**dict.fromkeys(dev[:14],'train'),**dict.fromkeys(dev[14:],'validation'),
            **dict.fromkeys(FC['nuScenes_partition']['independent'],'test')}


def chronological():
    with gzip.open(GATE/'training-windows.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line)
            if r['length']==40:
                yield r['scene'],r['camera'],r['condition'],r['observations']


def inputs(p, dynamic=None):
    # Numerical scales on sensor quantities and explicit availability indicators.
    # This function never reads any GT field, data association ID or teacher.
    v=lambda k:np.asarray(p[k],dtype=float)
    cols={}
    def put(name,x,log=False):
        a=np.asarray(x,dtype=float)
        if log:a=np.log1p(np.maximum(a,0))
        if a.ndim==1:cols[name]=a
        else:
            for j in range(a.shape[1]):cols[f'{name}_{j}']=a[:,j]
    for k in (1,2,4):put(f'mechanism_bit_{k}',(p['mechanism']&k)>0)
    put('response',v('source_strength'),True); put('scan_gap',v('scan_az_gaps'))
    put('ring',np.where(v('scan_ring')>=0,v('scan_ring'),np.nan));put('scan_support',v('scan_support'),True)
    put('xyz',v('xyz'));put('range',v('range_m'),True)
    put('azimuth',np.column_stack((np.sin(np.deg2rad(v('azimuth_deg'))),np.cos(np.deg2rad(v('azimuth_deg'))))))
    put('elevation',v('elevation_deg'))
    put('covariance_spectrum',v('cov_eigenvalues'),True)
    put('principal_abs',abs(v('cov_principal')));put('normal_abs',abs(v('cov_normal')))
    put('shape',v('geometry')[:,:3]);put('density',v('geometry')[:,3],True)
    put('degenerate',v('geometry_degenerate'));put('neighbor_distance',v('neighbor_distance'),True)
    put('neighbor_support',v('neighborhood_support'))
    pre={k:p[k][0] for k in ('pre_visibility','pre_edge_distance','pre_edge_count','pre_edge_direction',
                            'pre_edge_direction_consistency','pre_border_distance','pre_uv')} if dynamic is None else dynamic
    for flag in range(3):put(f'visibility_{flag}',pre['pre_visibility']==flag)
    put('edge_distances',pre['pre_edge_distance'],True)
    n=pre['pre_edge_count']
    put('edge_count',np.where(n>=0,n,np.nan),True)
    put('edge_dir_abs',abs(pre['pre_edge_direction']));put('edge_consistency',pre['pre_edge_direction_consistency'])
    put('signed_image_border',np.sign(pre['pre_border_distance'])*np.log1p(abs(pre['pre_border_distance'])))
    put('image_uv',pre['pre_uv'])
    return np.column_stack(tuple(cols.values())),list(cols)


def pack(job):
    scene,camera,condition,tokens,partition=job
    started=time.monotonic()
    zs=[];ws=[];AC=[];small=[]; counts=[]; features=[]; sums=[]; zero=cap=0
    for j,token in enumerate(tokens,1):
        pth=ARCH/scene/camera/(token+'.npz')
        with np.load(pth,allow_pickle=False) as p:
            z,names=inputs(p)
            assert p['conditions'].tolist()==[condition]
            w=p['weights'][ROW]; ids=p['feature_id']
            assert len(w)==len(z)==len(np.unique(ids))
            if not np.isfinite(w).all():raise ValueError(('missing chosen teacher in frozen matched population',scene,camera,token))
            assert w.min()>=-2e-7 and w.max()<=4+2e-7 and abs(w.mean()-1)<2e-7
            zero+=int((w<=2e-7).sum());cap+=int((w>=4-2e-7).sum())
            counts.append(len(w));sums.append(float(abs(w.sum()-len(w))));features.append((float(w.min()),float(w.max())))
            if partition=='test':continue
            zs.append(z.astype('float32'));ws.append(w.astype('float32'))
            d=p['delta'][CON,:A]
            rr=RAD[CON,None,None]
            a=(d[:,::2]-d[:,1::2])/(2*rr);c=(d[:,::2]+d[:,1::2])/rr**2
            np.testing.assert_allclose(d[:,::2],rr*a+.5*rr**2*c,atol=3e-15,rtol=0)
            encoded=np.concatenate((a,c),axis=0).reshape(78,len(w)).T.astype('float32')
            if j in (1,14,27,40) and partition=='train':
                ix=np.random.default_rng(20261126+j).choice(len(w),min(len(w),128),replace=False)
                small.append(encoded[ix])
            AC.append(encoded)
    result=dict(scene=scene,camera=camera,condition=condition,tokens=tokens,partition=partition,
                feature_counts=counts,bounds=[min(a for a,b in features),max(b for a,b in features)],
                max_sum_error=max(sums),zero=zero,cap=cap,names=names,seconds=time.monotonic()-started)
    proc=None
    if partition!='test':
        z=np.concatenate(zs); ac=np.concatenate(AC)
        folder=CACHE/(scene+'-'+camera);folder.mkdir(parents=True,exist_ok=True)
        for name,arr in [('z',z),('oracle',np.concatenate(ws)),('ac',ac),('counts',np.array(counts))]:
            np.save(folder/(name+'.npy'),arr,allow_pickle=False)
        result['view']=str(folder.relative_to(ROOT))
        if partition=='train':
            finite=np.isfinite(z)
            zs=np.where(finite,z,0).astype('float64')
            proc=(finite.sum(0),zs.sum(0),(zs*zs).sum(0),np.concatenate(small))
    return result,proc


def main():
    start=time.monotonic()
    split_map=split()
    save(ROOT/'scene-split.json',dict(rule='pre-outcome SHA-256 ordering of original development scenes',partitions=split_map))
    jobs=[(*r,split_map[r[0]]) for r in chronological()]
    assert len(jobs)==216 and len({(a,b) for a,b,*_ in jobs})==216
    rows=[]; n=s=q=None; probes=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for row,p in pool.map(pack,jobs):
            rows.append(row)
            if p:
                x,y,z,w=p
                n=x if n is None else n+x;s=y if s is None else s+y;q=z if q is None else q+z
                probes.append(w)
            if len(rows)%36==0:print('compact association verified',len(rows),flush=True)
    mu=np.divide(s,n,out=np.zeros_like(s),where=n>0)
    sd=np.sqrt(np.maximum(np.divide(q,n,out=np.ones_like(q),where=n>0)-mu**2,0))
    sd[sd<1e-6]=1.
    v=np.abs(np.concatenate(probes)).reshape(-1,6,13)
    scal=np.quantile(v,.95,axis=(0,2))
    assert np.isfinite(scal).all() and (scal>0).all()
    save(ROOT/'preprocessing.json',dict(names=rows[0]['names'],n_finite=n.tolist(),mean=mu.tolist(),std=sd.tolist(),
                                       missing='fill normalized zero, append one binary pair-aligned missing flag per physical input'))
    save(ROOT/'normalization.json',dict(scope='train scenes and A construction only',units=['loss/rad','loss/rad^2'],
         s_a=scal[:3].tolist(),s_c=scal[3:].tolist(),construction_deg=FC['construction_radii_deg'],
         estimator='P95 absolute per-feature pair coefficients; 128 rows at observations 1,14,27,40 per trajectory',
         samples_at_each_radius=int(len(v)*13)))
    counts={p:sum(r['partition']==p for r in rows) for p in ('train','validation','test')}
    assert counts=={'train':84,'validation':24,'test':108}
    save(ROOT/'association.json',dict(tracks=rows,counts=counts,window_lengths=LENGTHS,total_windows=4*len(rows),
         seconds=time.monotonic()-start,negative_oracle_statuses_excluded=0,
         hashes={n:hashlib.sha256((GATE/n).read_bytes()).hexdigest() for n in
                 ('TRAINING_READINESS.json','training-windows.jsonl.gz','construction-normalization.json','gate-results.json')}))
    print(counts,flush=True)


if __name__=='__main__':main()
