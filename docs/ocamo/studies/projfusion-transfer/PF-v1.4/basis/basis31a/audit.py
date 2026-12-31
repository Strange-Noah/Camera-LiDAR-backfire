"""Authorized controller only. Read a run in memory and re-score without images or scans."""
from pathlib import Path
import csv, gzip, json, sys, itertools
from hashlib import sha256
import numpy as np
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent
PF=HERE.parents[1]
sys.path.extend(map(str,(HERE.parent,PF,PF.parent/'PF-v1.3')))
from cloud import get, B
from score_basis import summary, angle
from analyze import check

def digest(b): return sha256(b).hexdigest()

def audit(doc, prior, inventory, tracks):
    prefix=doc['prefix']
    assert doc['bucket']==B and prefix=='projects/ocamo/projfusion/PF-v1.4/basis31a/'
    assert prior['spec_sha256']==doc['parent_spec'] and prior['inputs']==doc['inputs']
    assert [a['sha256'] for a in inventory['inputs']]==doc['inputs']
    assert inventory['development'] and not inventory['formal_started']
    entries={prefix+k:v for k,v in (doc['records']|doc['outputs']).items()}
    archive=prior['prefix']+'scalar.gz'
    entries[archive]=prior['outputs']['scalar.gz']
    assert entries[archive]['sha256']==doc['post']['archived.gz']
    scores=[inventory['prefix']+'pack-27a/score'+str(i) for i in range(2)]
    for i,k in enumerate(scores):
        entries[k]=inventory['inputs'][i]['score']
        assert entries[k]['sha256']==doc['post']['score'+str(i)]
    def fetch(k):
        b=get(k,entries[k]['sha256'])
        assert len(b)==entries[k]['bytes']
        return b
    with ThreadPoolExecutor(4) as pool:
        payload=dict(zip(entries,pool.map(fetch,entries)))
    files={k[len(prefix):]:v for k,v in payload.items() if k.startswith(prefix)}
    freeze=digest(files['spec.json'])
    assert doc['freeze']==freeze
    for key in ('done','readback.json','state','claim.json'):
        x=json.loads(files[key])
        assert x['freeze']==freeze
        if key!='claim.json': assert x['outputs']==doc['outputs']
    spec=json.loads(files['spec.json'])
    assert spec['files']==doc['files_used'] and spec['post']==doc['post']
    assert spec['parent']==prior['spec_sha256'] and spec['input_hashes']==prior['inputs']
    assert spec['bootstrap']==doc['bootstrap'] and spec['controller']==doc['controller']
    done=json.loads(files['done'])
    assert done['readback'] and done['stage']=='verified' and done['input_sha256']==doc['inputs']
    read=json.loads(files['readback.json'])
    assert read['absent'] and read['grant_removed']
    rows=json.loads(files['paired.json'])
    check(rows)
    metrics=json.loads(files['metrics.json'])
    assert summary(rows)==metrics
    truth=[json.loads(payload[k]) for k in scores]
    def unpack(b):
        return [json.loads(l) for l in gzip.decompress(b).splitlines()]
    streams=[unpack(files['original.gz']),unpack(files['virtual.gz']),unpack(payload[archive])]
    probes=unpack(files['probes.gz'])
    assert [len(a) for a in streams]==[1920]*3 and len(probes)==16
    keys=[k for k,x in streams[0][:48]]
    assert len(set(keys))==48
    def group(entries):
        result={k:[] for k in keys}
        for k,x in entries:result[k].append(x)
        assert all(len(z)==40 for z in result.values())
        return result
    orig,virt,archive=map(group,streams)
    probe={(k,d):x for k,d,x in probes}
    assert len(probe)==16 and len(tracks)==48
    def close(a,b):assert np.allclose(a,b,atol=1e-8,rtol=0)
    for k,r,old in zip(keys,rows,tracks):
        gt=truth[r['scene']-1][k]
        G=gt['true']
        assert gt['cohort']=='T565'
        assert r['index']==int(old['index']) and r['view']==gt['camera']==old['view']
        assert all(r[f]==gt[f]==old[f] for f in ('arm','crop'))
        assert abs(r['archive']['last']-float(old['ref']))<1e-5 and r['archive']['stable']==(old['stable_ref']=='True')
        a=orig[k]
        for label,xs in zip(('original','virtual','archive'),(a,virt[k],archive[k])):
            assert len({x['token'] for x in xs})==40
            close(r['initial'],angle(xs[0]['before'],G))
            close(r[label]['frame_deg'],[angle(x['after'],G) for x in xs])
            close(r[label]['step_deg'],[angle(y[2],G) for y in xs[0]['steps']])
            assert r[label]['no_points']==sum(x['status']=='NO_POINTS' for x in xs)
            assert r[label]['max_camera_error_m']==max(x.get('basis_error_m',0) for x in xs)
            for j,x in enumerate(xs):
                assert x['status'] in ('OK','NO_POINTS') and len(x['steps'])==(3 if x['status']=='OK' else 0)
                if j:close(xs[j-1]['after'],x['before'])
                for f in ('token','camera','arm','crop'):assert x[f]==a[j][f]
                if not j or (label=='virtual' and r['crop']=='initial'):assert x['sample_hash']==a[j]['sample_hash']
        assert sum(x['sample_hash']!=y['sample_hash'] for x,y in zip(a,virt[k]))==r['virtual_hash_changes']
        def gap(xs):return max(angle(x['after'],y['after']) for x,y in zip(a,xs))
        close(r['archived_max'],gap(archive[k]))
        if r['view']=='CAM_FRONT':
            close(r['front_control_max'],gap(virt[k]))
            for d in (90.,180.):
                p=probe[k,d]
                assert p['sample_hash']==a[0]['sample_hash'] and p['token']==a[0]['token']
                close(r['probes'][str(d)]['delta_deg'],angle(p['after'],a[0]['after']))
                close(r['probes'][str(d)]['step_deg'],[angle(st[2],G) for st in p['steps']])
    print('All object hashes and lengths checked. Re-scored 3 x 1920 frame ends and 16 probes.')
    return {k:files[k] for k in ('paired.json','metrics.json')}

if __name__=='__main__':
    load=lambda p:json.loads(p.read_bytes())
    doc=load(HERE/'delivery.json')
    tracks=[r for r in csv.DictReader((PF/'angles/tracks.csv').open()) if r['mode']=='24']
    results=audit(doc,load(PF/'angles/delivery.json'),load(PF/'inventory.json'),tracks)
    for k,v in results.items():assert v==(HERE/k).read_bytes()
