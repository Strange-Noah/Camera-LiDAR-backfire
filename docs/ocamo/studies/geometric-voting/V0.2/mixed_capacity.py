"""Read-only sensitivity calculation for mixed d28a evidence. All units decimal.
Reuses the two original scenarios from PARALLEL_CAPACITY.md. Fixed calibration
sample, no forecast of front storage, retries, scores, or total R2 usage.
"""
import json
from concurrent.futures import ThreadPoolExecutor
import formal as f
import gateway as g
from vote_capacity import read,prefix,sizes,length
from cloudio import digest,enc,ensure

def report():
    g.connect()
    M=read(prefix('plan')+'matrix.json')
    m=json.loads(g.get(prefix('meta')+'receipt.json',f.META_SHA))
    ensure(digest(enc(f.matrix(m['population'])))==M['task_hash'],'population')
    s=M['order'][0]
    cams=m['inputs'][s]['tasks']
    front=sizes(g.accepted('v02-arc06-d28a')['scenes'][s])
    fit=[v for i in range(2) for v in read(prefix('plan')+'fit-final-%d.json'%i).values()]
    p=prefix('s000b00')
    spec=read(p+'spec.json')
    ids=json.loads(g.get(p+'expected.json',spec['expected']))['episodes']
    ensure(len(fit)==168 and len(ids)==66 and ids==next(f.batches(cams,66)),'old format')
    with ThreadPoolExecutor(4) as pool:
        j=list(pool.map(read,[p+'journal/'+u+'.json' for u in ids[:14]]))
    ensure(all(h['uid']==u and cams[u]==0 and h['spec']==digest(enc(spec)) and h['states']==320
               and sum(x['bytes'] for x in h['parts'])==h['bytes'] for u,h in zip(ids,j)),'journals')
    known=(sum(length(v) for v in fit)+sum(v['bytes'] for v in j))/1e9
    # The remaining 52 may eventually have journals. Always reproduce the same snapshot here.
    legacy=known+sum(front[cams[u]]*17.58 for u in ids[14:])/1000
    print('182 journal or manifest GB',round(known,3),'234 projected old GB',round(legacy,3))
    checks=json.loads(g.get(prefix('codec1')+'receipt.json','0b7d846ded8146a901c5332cff2b5d06783ac37184765b64395f4bbf8eed189f'))['checks']
    ensure(len(checks)==13 and checks==g.accepted('v02-codec1-d28a')['checks'],'gate')
    for label,rows in [('pooled',checks),('fit only',checks[:12])]:
        r=sum(v['after'] for v in rows)/sum(v['before'] for v in rows)
        for v in (5805,6843):
            print(label,'old scenario GB',v,'all compact GB',round(v*r,2),
                  'mixed GB',round(legacy+(v-legacy)*r,2))
if __name__=='__main__':report()
