"""Read-only acceptance of the first fully matched formal Line A epoch."""
import argparse
from collections import defaultdict
from hashlib import sha256
import gzip,json,math
from pathlib import Path
from statistics import correlation, mean, median
import sys

ARMS=('N0','N1-medium','N2','N3')

def read(path):
    return json.loads(path.read_bytes())

def ordered_paths(path):
    return sorted(path.glob('*.json'))

def groups(root):
    for arm in ARMS:
        base=root/arm
        paths=ordered_paths(base/'train/01')
        probes=ordered_paths(base/'validation/01')
        warm=ordered_paths(base/'train'/('02' if arm=='N0' else '01'))
        yield arm,base,paths,probes,warm

def snapshot(root):
    return {'live':read(root/'A_FORMAL_LIVE.json'),'arms':{
        arm:{'train':len(p),'validation':len(v),'hot_train':len(w),'accepted':(b/'epoch-01.json').exists()}
        for arm,b,p,v,w in groups(root)}}

def cache_inventory(prior, stage_s):
    import numpy as np
    from phase_ii.common import identity,population
    from phase_ii.line_a.exact_cache import ExactTrackCache
    from phase_iii.execution import digest
    cache=ExactTrackCache(prior/'stage-s/exact-cache','Xnew',{
      'phase_ii_module':digest(Path(ExactTrackCache.__init__.__code__.co_filename)),
      'phase_iii_candidate':digest(stage_s)})
    out={}
    for split in ('train','validation'):
        keys=[]
        for i,t in enumerate(population(split)):
            k=identity(dict(configuration=cache.configuration,scene=t.scene,camera=t.camera,
                            condition=t.condition,partition=t.partition,observations=t.tokens))
            path=cache.root/(k+'.npz')
            ok=False
            if path.is_file():
                with np.load(path,allow_pickle=False) as p:
                    ok=str(p['identity'])==k and len(p['counts'])==40
            keys.append({'ordinal':i,'cache_key':k,'verified':ok,'bytes':path.stat().st_size if ok else 0})
        out[split]=keys
    return out

def endpoints(rows,fields):
    result={}
    for field in fields:
        y=[r[field] for r in rows if r.get(field) is not None]
        if not y:continue
        result[field]={'first_21_mean':mean(y[:21]),'last_21_mean':mean(y[-21:]),
                       'whole_mean':mean(y),'median':median(y)}
    return result

def quantile(vals,q):
    v=sorted(vals); at=(len(v)-1)*q; i=int(at)
    return v[i]+(at-i)*(v[min(i+1,len(v)-1)]-v[i])

def correlations(rows):
    values={}
    for left,right in [('loss','frame_mean_hard_minimum'),('loss','projection_saturated_fraction'),
                       ('gradient_l2','projection_saturated_fraction'),('loss','gradient_l2')]:
        a,b=([x[k] for x in rows] for k in (left,right))
        if not any(x is None for x in a+b) and len(set(a))>1 and len(set(b))>1:
            values[left+'__'+right]=correlation(a,b)
    return values

arg=argparse.ArgumentParser()
arg.add_argument('root',type=Path)
arg.add_argument('--mode',choices=('status','summary','raw'),default='status')
arg.add_argument('--prior',type=Path)
arg.add_argument('--stage-s',type=Path)
cfg=arg.parse_args()
root=cfg.root
live=snapshot(root)
if cfg.mode=='status':
    print(json.dumps(live));sys.exit()
assert all(x['accepted'] and x['train']==84 and x['validation']==24 and x['hot_train']==84 for x in live['arms'].values())
if cfg.mode=='raw':
    with gzip.GzipFile(fileobj=sys.stdout.buffer,mode='wb',mtime=0,compresslevel=4) as gz:
        def emit(row):
            gz.write((json.dumps(row,separators=(',',':'),allow_nan=False)+'\n').encode())
        emit(dict(format='accepted formal A-II first matched epoch and hot timing',architectures=ARMS,
                  per_arm={'train':84,'validation_trajectories':24,'validation_frames':960},hot_n0_epoch=2))
        for arm,base,train,val,warm in groups(root):
            for kind,paths in [('train_epoch01',train),('validation_epoch01',val),('hot_train_epoch02',warm if arm=='N0' else [])]:
                for path in paths:
                    raw=path.read_bytes()
                    emit({'architecture':arm,'kind':kind,'ordinal':int(path.stem),
                          'receipt_sha256':sha256(raw).hexdigest(),'result':json.loads(raw)})
    sys.exit()

inventory=cache_inventory(cfg.prior,cfg.stage_s)
assert all(x['verified'] for v in inventory.values() for x in v)
assert len(inventory['train'])==84 and len(inventory['validation'])==24

from phase_iii.execution import digest
results={}
for arm,base,paths,probes,warm in groups(root):
    closure=read(base/'epoch-01.json')
    assert digest(base/'epoch-01.pt')==closure['checkpoint_sha256']
    train=[read(x) for x in paths]; hot=[read(x) for x in warm]
    assert sorted(t['track'] for t in train)==list(range(84))
    assert sorted(t['track'] for t in hot)==list(range(84))
    val=[frame for path in probes for frame in read(path)]
    assert len(val)==960
    first,last=max(p.stat().st_mtime for p in paths), max(p.stat().st_mtime for p in probes)
    fields=('loss','frame_mean_hard_minimum','projection_saturated_fraction','gradient_l2','max_mass_residual')
    def metrics(split):
        rows=[f[split] for f in val]
        return {k:mean(v) for k in ('hard_minimum','mean_abs_signed_loss','mean_positive_response','correct')
                   if (v:=[p[k] for p in rows if p[k] is not None])}
    hot_wall=max(p.stat().st_mtime for p in warm)-min(p.stat().st_mtime for p in warm)+hot[0]['total_s']
    results[arm]={
      'metrics_epoch1':endpoints(train,fields),
      'pearson_across_track_updates':correlations(train),
      'training_zero_gradient_updates':[x['update'] for x in train if x['gradient_l2']==0],
      'training_zero_gradient_count':sum(x['gradient_l2']==0 for x in train),
      'validation_zero_true_effective_mass_frames':sum(f['true_effective_mass']==0 for f in val),
      'validation_mean_true_effective_mass':mean(f['true_effective_mass'] for f in val),
      'validation_flat_frames':sum(max(map(abs,f['held_out']['signed_response']))<=1e-12 for f in val),
      'validation':{'seconds':last-first,'from_last_training_receipt_to_last_validation_receipt':True,
                    'trajectories':24,'frames':960,'cache':'first validation pass' if arm=='N0' else 'shared warm validation cache',
                    'construction':metrics('construction'),'held_out':metrics('held_out')},
      'warm_train':{'epoch':2 if arm=='N0' else 1,'total_instrumented_s':sum(x['total_s'] for x in hot),
                    'elapsed_with_checkpoints_s':hot_wall,'tracks_per_minute':84*60/hot_wall,
                    'loader_median_s':median(x['load_s'] for x in hot),'loader_p95_s':quantile([x['load_s'] for x in hot],.95),
                    'peak_rss_kib':max(x['peak_rss_kib'] for x in hot)},
      'checkpoint':{'path':f'{arm}/epoch-01.pt','sha256':closure['checkpoint_sha256'],'bytes':(base/'epoch-01.pt').stat().st_size}}
    if arm=='N3':
        gaps=[f['solver']['gap'] for f in val]
        results[arm]['predicted_space_gap']={'mean':mean(gaps),'p50':median(gaps),'p95':quantile(gaps,.95)}
out={'first_epoch_complete_at':max((root/arm/'epoch-01.json').stat().st_mtime for arm in ARMS),'architectures':results,'coverage':inventory,'live':live,'response_strength_scope':'Full validation of accepted epoch checkpoint; per-update strength was not recorded.'}
print(json.dumps(out,allow_nan=False))
