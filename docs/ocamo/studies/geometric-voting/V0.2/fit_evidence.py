"""Consolidate accepted d28a Fit runs. No submission, sensor data or scoring."""
from collections import Counter
import json,sys
from pathlib import Path
import admission,formal,gateway as g,fit_resume as fit
from cloudio import digest,enc,ensure

def piece(i):
    sources,stats=formal.pressure_receipts(i)
    tasks=fit.tasks(i)
    ensure(set(sources)==set(tasks) and Counter(x['camera'] for x in tasks.values())==dict.fromkeys(range(6),14),'Fit matrix')
    replay=fit.prior(fit.tag('audit'+str(i)),formal.FIT_REV)
    seen=set()
    for row in replay['reports']:
        k=row['uid']
        ensure(k not in seen and row['states']==320,'unique replay')
        ensure(all(row[a]==sources[k][a] for a in ['bytes','trace','sha256']),'replayed payload')
        seen.add(k)
        if 'parts' in sources[k]:
            parts=sources[k]['parts']
            ensure(len(parts)>0 and sum(p['bytes'] for p in parts)==row['bytes'],'payload length')
    ensure(seen==set(tasks),'replay coverage')
    return dict(inputs=stats['inputs'],objects=sources,seconds_replay=replay['wall'],
                replay_peak_child_KiB=max(v['peak'] for v in replay['reports'])),stats

def evidence():
    ensure(g.exists(g.ref(fit.tag('audit1'))+'accepted.json'),'replay not accepted')
    cov=formal.coverage(admission.POSITIVE)
    stages={'v02-front0-d28a':fit.BASE,fit.DST:fit.READER}
    stages.update({fit.tag(k):formal.FIT_REV for k in fit.SEQUENCE})
    closures={}
    for t,rev in stages.items():
        p=g.ref(t)
        r=fit.prior(t,rev)
        if t.startswith('v02-front'):
            ensure(r['old_compared'] and len(r['blobs'])==7 and all(x['count']==40 for x in r['blobs']),'front')
        ack=json.loads(g.get(p+'accepted.json'))
        ensure(ack['receipt']==digest(enc(r)) and ack['revision']==rev,'receipt')
        closures[t]=dict(revision=rev,receipt=ack['receipt'],spec=r['spec'])
    p=g.ref(fit.SRC)
    ensure(not g.exists(p+'temporary.grant') and digest(g.get(p+'spec.json'))==fit.PIN,'source')
    ensure(json.loads(g.get(p+'heartbeat.json'))['phase']=='failed','recovered attempt')
    checked,stats=zip(*(piece(i) for i in range(2)))
    keys=[u for c in checked for u in c['objects']]
    ensure(len(keys)==len(set(keys))==168,'overlap')
    size=sum(x['bytes'] for c in checked for x in c['objects'].values())
    ensure(size==28381768358,'Fit bytes')
    return dict(scope='d28a Fit engineering only',coverage=formal.COVERAGE_RECEIPT,
                positive=admission.POSITIVE,closures=closures,recovered_source=fit.PIN,
                verifier=digest(Path(__file__).read_bytes()),fits=checked,
                episodes=len(keys),arm_states=len(keys)*40*8,payload_bytes=size,
                proposed_batch_limit=formal.capacity(stats),planned_episodes=cov['events'],
                formal_anchor_join_required=True)

def run(action):
    ensure(action in ('check','archive','readback'),'action')
    g.connect()
    data=evidence();b=enc(data)
    path=g.base+'evidence/fit-d28a-'+digest(b)+'.json'
    if action=='archive':formal.immutable(path,b)
    if action!='check':ensure(g.get(path,digest(b))==b,'independent evidence readback')
    print(action,digest(b),len(b),data['episodes'],data['arm_states'],data['payload_bytes'],data['proposed_batch_limit'])
    for r in data['fits']:print('replay',round(r['seconds_replay'],2),r['replay_peak_child_KiB'])
    print('audit1 receipt',data['closures'][fit.tag('audit1')]['receipt'])
if __name__=='__main__':run(sys.argv[1])
