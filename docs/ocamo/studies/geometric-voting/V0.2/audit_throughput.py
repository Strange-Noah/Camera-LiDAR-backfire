"""Read-only d28a engineering audit. No task submission, raw inputs, labels or grants.
Use under the existing controller environment. Print aggregates only.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import gateway as g
from cloudio import digest,ensure

ROOT=g.ref('v02-plan-d28a')
GATE='bb4f83a43f12de1dc17b31ff6e0ea5653deeb9e268b3d8e718cfcf71b729eaf8'
RUN='e48678764e874abd1f6c7b70abe57a86c1b55f0eed09d5baeac3d62250e6f558'
FIRST='v02-s001b00-d28a'

def summary(rows):
    totals=Counter()
    for x in rows:
        r=x['reuse']
        ensure(0<=r['reuse']<=r['geometry'] and 0<=r['pruned']<=r['iterations']
               and 0<=r['matched_from_cache']<=r['iterations']-r['pruned'],'counts')
        totals.update(r)
    return dict(trajectories=len(rows),states=sum(x['states'] for x in rows),
                size=sum(x['bytes'] for x in rows),cpu_seconds=round(sum(x['cpu'] for x in rows),3),
                worker_wall_sum=round(sum(x['wall'] for x in rows),3),counters=dict(totals))

def audit():
    g.connect()
    plan=json.loads(g.get(ROOT+'speed-gate-v1.json',GATE))
    run=json.loads(g.get(ROOT+'throughput-v1.json',RUN))
    ensure(run['cap']==4 and run['gate']==GATE and run['modules']==plan['modules'],'plan')
    tag='v02-speed1-d28a'
    gate=g.accepted(tag)
    ensure(gate==json.loads(g.get(g.ref(tag)+'receipt.json',run['receipt']))
           and json.loads(g.get(g.ref(tag)+'spec.json'))['modules']==plan['modules'],'receipt')
    rows=gate['checks']
    ensure(len(rows)==len(plan['cases'])==4 and len({x['uid'] for x in rows})==4,'samples')
    old=g.ref(plan['reference'])
    reference=digest(g.get(old+'spec.json'))
    def pair(item):
        case,row=item
        j=json.loads(g.get(old+'journal/'+case['uid']+'.json'))
        ensure(j['spec']==reference and j['states']==row['states']==320 and
               all(case[k]==j[k]==row[k] for k in ('uid','trace','sha256','bytes')),'replay')
        return j['wall']
    with ThreadPoolExecutor(4) as pool:
        baseline=list(pool.map(pair,zip(plan['cases'],rows)))
    print('replay',summary(rows),'old_worker_wall_sum',round(sum(baseline),3),
          'wall',round(gate['wall'],3),'utilization',round(sum(x['cpu'] for x in rows)/(4*gate['wall']),5),
          'peak_bytes',gate['after'].get('memory.peak'))

    # Stable prefix of the first formal batch. R2 journal timestamps are server-side.
    q=g.ref(FIRST)
    b=g.get(q+'spec.json')
    spec=json.loads(b)
    ensure(spec['tag']==FIRST and spec['modules']==run['modules'] and spec['scope']=='run','package')
    expected=json.loads(g.get(q+'expected.json',spec['expected']))
    ids=expected['episodes']
    ensure(len(set(ids))==len(ids)==66 and expected['n']==40,'batch')
    def listing(prefix):
        for page in g.s.get_paginator('list_objects_v2').paginate(Bucket=g.B,Prefix=q+prefix):
            yield from page.get('Contents',[])
    complete=sorted(listing('journal/'),key=lambda x:(x['LastModified'],x['Key']))
    ensure({x['Key'] for x in complete}<={q+'journal/'+u+'.json' for u in ids},'unexpected journal')
    sizes={x['Key']:x['Size'] for x in listing('episodes/')}
    def check(obj):
        j=json.loads(g.get(obj['Key']))
        ensure(obj['Key']==q+'journal/'+j['uid']+'.json' and j['spec']==digest(b) and
               j['states']==8*expected['n'],'journal')
        key=q+'episodes/'+j['uid']+'.bin'
        idx=json.loads(g.get(key,j['index']['sha256']))
        ensure(all(j[k]==idx[k] for k in ('bytes','sha256','parts')) and
               sizes[key]==j['index']['bytes'] and sum(x['bytes'] for x in j['parts'])==j['bytes']
               and all(sizes[key+'.part%03d'%i]==x['bytes'] for i,x in enumerate(idx['parts'])),'layout')
        return j
    with ThreadPoolExecutor(4) as pool:
        sample=list(pool.map(check,complete[:4]))
    print('first formal batch','journal_count',len(complete),'expected',len(ids),
          'sample',summary(sample),'parts',sum(len(x['parts']) for x in sample),
          'worker_wall',[round(x['wall'],2) for x in sample])
    # This checks the metadata and sizes. Batch acceptance uses independent payload
    # readback by the private worker after all predictions have been persisted.

if __name__=='__main__':audit()
