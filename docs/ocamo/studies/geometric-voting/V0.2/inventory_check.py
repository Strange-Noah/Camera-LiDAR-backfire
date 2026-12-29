"""Private CPU coverage preflight. Read trainval metadata and names, no sensor bytes or scoring."""
from collections import Counter
import json,os,tempfile
from pathlib import Path
from cloudio import enc,ensure,digest,fetch,persist,progress,fault
from prepare_v import CAM,rows
from panel import key,select,matrix
from population import metadata
from admission import POSITIVE,validate

def membership(expected,parts):
    by_scene={};seen=set()
    for part,b in parts:
        ensure(len(b)%16==0,'index size')
        for i in range(0,len(b),16):
            h=b[i:i+16]
            if h not in expected:continue
            ensure(h not in seen,'duplicate member')
            seen.add(h);s=expected[h]
            ensure(by_scene.setdefault(s,part)==part,'split archive')
    ensure(len(seen)==len(expected),'missing members')
    return by_scene

def check(job,root):
    ensure(job['positive'][1]==POSITIVE,'admission')
    approved=json.loads(fetch(job['positive']));validate(approved)
    old=job['legacy'];pool=approved['scenes']
    ensure(len(old)==18 and set(old).isdisjoint(pool),'disjoint')
    permitted=set(pool)|set(old)
    metadata(root,job['meta'])
    def read(k):return rows(root/k)
    names={r['token']:r for r in read('scene') if r['token'] in permitted}
    ensure(names.keys()==permitted,'scene join')
    logs={r['log_token'] for r in names.values()}
    place={r['token']:r['location'] for r in read('log') if r['token'] in logs}
    chain={r['token']:r for r in read('sample') if r['scene_token'] in permitted}
    samples={}
    for s,r in names.items():
        a=[];t=r['first_sample_token']
        while t:
            ensure(t not in a and chain[t]['scene_token']==s,'chain')
            a.append(t);t=chain[t]['next']
        ensure(a[-1]==r['last_sample_token'] and 39<=len(a)==r['nbr_samples']<=41,'length')
        if s in old:
            wanted=old[s]['tokens']
            ensure(len(wanted)==40 and [t for t in a if t in set(wanted)]==wanted,'legacy order')
            a=wanted
        samples[s]=a
    link={t:{} for a in samples.values() for t in a}
    ensure(len(link)==sum(map(len,samples.values())),'duplicate frames')
    streams=(*CAM,'LIDAR_TOP')
    progress(job,'joined',candidates=len(pool),legacy=len(old))
    for r in read('sample_data'):
        t=r['sample_token']
        if t not in link or not r['is_key_frame']:continue
        f=r['filename'];c=f.split('/')[-2]
        if c in streams:
            ensure(c not in link[t] and f.startswith('samples/'+c+'/'),'channel')
            link[t][c]=(f,r['calibrated_sensor_token'])
    ensure(all(set(x)==set(streams) for x in link.values()),'seven streams')
    cal={r['token']:[r[k] for k in ('translation','rotation','camera_intrinsic')] for r in read('calibrated_sensor')}
    base={};ext={}
    for s,r in names.items():
        desc=r['description'].lower();log=r['log_token'];first=link[samples[s][0]]
        x=dict(log=key('log',log),frames=len(samples[s]),release='trainval',approved_dev=True,
               streams=7,location=place[log],night='night' in desc,rain='rain' in desc,
               rig=key('rig',[cal[first[c][1]] for c in streams]))
        if s in old:base[s]=dict(x,split=old[s]['split'])
        else:ext[s]=dict(x,m135=pool[s]['m135'])
    l0={v['log'] for v in base.values()};l1={v['log'] for v in ext.values()}
    ensure(len(l0)==10 and len(l1)==50 and l0.isdisjoint(l1),'log isolation')
    pop=select(base,ext)
    uid={s:digest(('OExCa_Vote_v0.1|'+s).encode()) if s in old else key('scene',s) for s in pop}
    blind={uid[s]:dict(r,id=uid[s]) for s,r in pop.items()}
    plan=matrix(blind);total=sum(len(samples[s]) for s in pop)
    expected={bytes.fromhex(digest(link[t][c][0].encode())[:32]):uid[s] for s in pop for t in samples[s] for c in streams}
    ensure(len(expected)==total*7 and len(blind)==138,'unique names')
    progress(job,'routing',scenes=138,frames=total)
    route=membership(expected,((k,fetch(v)) for k,v in sorted(job['names'].items())))
    ensure(route.keys()==blind.keys(),'routing')
    return dict(scope='metadata coverage only',positive=POSITIVE,old=len(old),extension=len(pop)-len(old),
        logs=len({x['log'] for x in pop.values()}),frames=total,members=len(expected),archives=dict(Counter(route.values())),
        lengths=dict(Counter(len(samples[s]) for s in pop)),events=len(plan),states=8*sum(x[-1] for x in plan.values()),
        population=digest(enc(blind)),matrix=digest(enc(plan)),routing=digest(enc(route)))

def run(job):
    try:
        ensure(job['mode']=='coverage' and set(job)=={'mode','legacy','positive','meta','names','heartbeat','receipt','modules','spec'},'scope')
        ensure(not any(os.path.exists('/dev/nvidia'+str(i)) for i in range(8)),'CPU only')
        progress(job,'start')
        with tempfile.TemporaryDirectory() as d:r=check(job,Path(d))
        result=persist(job['receipt'],enc(dict(r,spec=job['spec'])))
        progress(job,'ok',**result)
    except BaseException as e:
        fault(job,e)
        raise RuntimeError('private coverage failure') from None
