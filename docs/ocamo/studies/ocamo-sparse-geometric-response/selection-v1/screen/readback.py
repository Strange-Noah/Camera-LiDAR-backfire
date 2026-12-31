"""Independent accounting and paired statistics from immutable worker records."""
from plan import *
from statistics import mean,median
from collections import Counter,defaultdict
import argparse,gzip,math
def read(path,task,cal_sha=None):
    b=path.read_bytes()
    x=json.loads(gzip.decompress(b))
    insist(x['task']==task and x['registration']==REG and x['schedule']==sha(enc(make()))
           and x['engine']==ENGINE and x['solver']=='one','unexpected task')
    if cal_sha is not None:
        insist(x['cal_sha']==cal_sha,'calibration changed')
    insist(set(x['loops'])==set(task['arms']),'arm coverage')
    for label,r in x['loops'].items():
        trace=r['trace']
        insist([v['frame'] for v in trace]==list(range(N)),'clock coverage')
        for j,v in enumerate(trace):
            valid=v['kind']!='NO_RESULT'
            insist(v['kind'] in ('KEEP','MOVE','NO_RESULT') and valid==(v['available'] is not None)
                   and 0<=v['calls']<=12 and v['history']<=min(j,4 if label in ('mean','rank','medoid','median') else 5),
                   'invalid decision')
            if not valid:
                insist(abs(v['before_error']-v['error'])<=1e-8,'stale result moved')
            if valid:
                insist(0<=v['available']<=v['done'] and (task['kind']=='fixed' or v['available']<=BUDGET),'late commit')
            insist(math.isfinite(v['error']) and 0<=v['error']<=180,'angle')
        n=sum(v['delivery'] is not None and v['delivery']<r['metrics']['H'] for v in trace)
        insist(n==r['metrics']['fresh'],'fresh count')
    if task['kind']=='fixed':
        records=x['static']['records']
        insist([v['frame'] for v in records]==list(range(N)),'static coverage')
        for j,r in enumerate(records):
            if r['status']=='ok':
                insist(r['history_n']<=min(j,5),'prior window')
                for a in r['methods'].values():
                    if a is not None and a['error'] is not None:
                        insist(0<=a['winner']<x['static']['H'] and a['excess']>=-1e-9,'invalid H')
        z=records[ANCHOR]
        if x['cal_sha'] and z['status']=='ok':
            insist(len(z['paired']['rows'])==9,'anchors')
        if x['cal_sha'] and task['event']=='original':
            rows=z['study']
            names=['G']+[f'{r:g}{s:+d}{a}' for r in (.01,.5,2,5) for a in 'xyz' for s in (1,-1)]
            if len(rows)==30:
                names.append('blind_competitor')
            names+=['A','B','now','past']
            insist([q['center'] for q in rows]==names,'1B coverage')
            for j,q in enumerate(rows):
                if q['status']=='lp_ok':
                    insist(set(q['variants'])==({'strict','relaxed'} if j<7 or j>=len(rows)-4 else {'strict'}),'paired floor')
                    for v in q['variants'].values():
                        if v['accepted']:
                            insist(v['violation']<=2e-7 and v['r_prim']<=2e-7 and v['held_pairs']==64,'invalid QP')
    return x,sha(b)

def describe(values):
    v=[x for x in values if x is not None]
    return dict(n=len(v),mean=mean(v) if v else None,median=median(v) if v else None)
def bykey(rows,keys):
    return {k:describe([v.get(k) for v in rows]) for k in keys}
def summarize(folder,cal_sha=None):
    missing=[]; rows=[]; paired=[]; files={}
    times=defaultdict(list); centers=[]; shifts=[]; task_meta=[]; statics=[]
    counts=Counter()
    for task in tasks():
        key=task['id']
        path=folder/(key+'.json.gz')
        if not path.is_file():
            missing.append(key)
            continue
        x,h=read(path,task,cal_sha)
        files[key]=h
        lab='clock' if task['kind']=='clock' else ('original' if task['event']=='original' else task['event'][:-2])
        meta=dict(track=task['track'],event=task['event'],scene=x['scene'],group=lab)
        task_meta.append(dict(**meta,wall=x['wall_s'],rss=x['rss_kib'],cal_sha=x['cal_sha'],input=x['input_sha']))
        arms=x['loops']; base=arms['all']['metrics']
        for a,r in arms.items():
            s=r['metrics']
            rows.append(dict(**meta,arm=a,**s))
            times[lab+'.'+a].extend(v['done'] for v in r['trace'])
            ref={'cross':'self','past':'past_direct','current':'current_direct','past_direct':'current_direct',
                'd1':'random','d2':'random','d3':'random','d4':'random'}.get(a,'all')
            comps={ref,'all'}|({'current'} if a=='past' else set())
            for y in sorted((comps&set(arms))-{a}):
                b=arms[y]['metrics']
                p={k:None if s[k] is None or b[k] is None else s[k]-b[k] for k in
                   ('A','E','fresh','moves','harm','cap','stable','active','preserved')}
                paired.append(dict(**meta,arm=a,comparison=y,**p))
        if lab=='clock':
            continue
        a=x['static']['records'][ANCHOR]
        for rec in x['static']['records']:
            if rec['status']!='ok':
                counts['no_points']+=1
                continue
            times['bank'].append(rec['bank_s'])
            m=rec['methods']
            statics.append(dict(**meta,frame=rec['frame'],min_error=x['static']['nearest'],
                methods={k:None if v is None else v['error'] for k,v in m.items()},
                reference=rec['reference'],history_n=rec['history_n'],temporal=rec['temporal']))
        def solve_log(q,tag):
            counts[tag+'.'+q['status']]+=1
            if 'lp_s' in q:
                times[tag+'.lp'].append(q['lp_s'])
            for n,z in q.get('variants',{}).items():
                counts[tag+'.'+n+'.'+('pass' if z['accepted'] else 'fail')]+=1
                times[tag+'.'+n].append(z['qp_s'])
        for k,q in a.get('paired',{}).get('rows',{}).items():
            solve_log(q,'half' if k.startswith(('self','cross','group_G')) else 'full')
        for q in a.get('study',[]):
            solve_log(q,'1B')
            for variant,v in q.get('variants',{}).items():
                if not v['accepted']:
                    continue
                v0=a['study'][0].get('variants',{}).get(variant,{})
                cost=None
                if v.get('excess') is not None and v0.get('excess') is not None:
                    cost=v['excess']-v0['excess']
                centers.append(dict(**meta,center=q['center'],version=variant,
                    offset=q['reference_error'],coverage_Z=q['nearest_Z'],equal=q['equal_G_minus_Z'],
                    weighted=v['G_minus_Z'],held=v['held_positive_pairs'],held_equal=64*q['equal_two_sided'],
                    error=v['selected_error_deg'],excess_cost=cost,overlap=v.get('overlap'),
                    rms=v.get('rms_to_G'),uniform=v['rms_uniform'],mass=v['mass'],cross=v.get('cross')))
    insist(len(set(x['cal_sha'] for x in task_meta))<=1,'mixed calibration')
    for track in TRACKS:
        matched=[q for q in task_meta if q['track']==track and q['group']!='clock']
        insist(len({q['input'] for q in matched})<=1,'different inputs across starts')
        insist(len({q['scene'] for q in matched})<=1,'scene changed across starts')
    for arm in sorted(set(r['arm'] for r in rows)):
        for group in ['original','0.5','5','clock']:
            subset=[r for r in rows if r['arm']==arm and r['group']==group]
            if subset:
                shifts.append(dict(arm=arm,group=group,events=len(subset),
                   metrics=bykey(subset,['stable','cap','active','preserved','A','E','moves','harm','fresh','over','p95'])))
    return dict(missing=missing,files=files,anchors=dict(counts),private_centers=centers,
        calibration_bound=bool(task_meta and task_meta[0]['cal_sha']),private_tasks=task_meta,
        private_event_rows=rows,private_paired=paired,private_static=statics,aggregate=shifts,
        timing={k:describe(v) for k,v in times.items()},formal=False)
if __name__=='__main__':
    import os
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('new_summary',type=Path)
    p.add_argument('--cal-sha')
    a=p.parse_args()
    q=summarize(a.directory,a.cal_sha)
    with a.new_summary.open('xb') as f:
        f.write(enc(q))
    print(json.dumps({k:q[k] for k in ('missing','calibration_bound','anchors')}))
