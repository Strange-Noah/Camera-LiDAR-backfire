"""Private d28a aggregate observation. Reads journals only, never issues grants."""
import json,os
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import gateway as g
import formal as f
from cloudio import digest,enc,ensure
from vote_capacity import read,prefix,sizes
def report():
    g.connect()
    cfg=read(prefix('plan')+'lookahead-v1.json')
    ensure(cfg['base']==os.environ['OCAMO_REVISION'] and cfg['limit']==5,'owner')
    m=json.loads(g.get(prefix('meta')+'receipt.json',f.META_SHA))
    M=read(prefix('plan')+'matrix.json')
    ensure(digest(enc(f.matrix(m['population'])))==M['task_hash']==cfg['matrix'],'matrix')
    s=M['order'][0]
    group=m['inputs'][s]['tasks']
    front=sizes(g.accepted('v02-arc06-d28a')['scenes'][s])
    prior=set();seen=set();summaries=[[] for _ in range(6)]
    for tag in ('s000b00','s000b01'):
        path=prefix(tag)
        spec=read(path+'spec.json')
        b=json.loads(g.get(path+'expected.json',spec['expected']))
        ids=set(b['episodes'])
        ensure(spec['parent']==cfg['base'] and spec['scope']=='run' and not ids.intersection(prior),'scope')
        prior.update(ids)
        ls=g.s.list_objects_v2(Bucket=g.B,Prefix=path+'journal/')
        for x in ls.get('Contents',[]):ensure(x['Size']<256000,'journal size')
        with ThreadPoolExecutor(6) as pool:
            for j in pool.map(read,[x['Key'] for x in ls.get('Contents',[])]):
                u=j['uid']
                ensure(u in ids and u not in seen and j['spec']==digest(enc(spec)) and j['states']==320 and
                       j['bytes']==sum(x['bytes'] for x in j['parts']),'journal')
                seen.add(u)
                summaries[group[u]].append([j['bytes']/1e6,j['wall'],sum(x[-1] for x in j['counts'])])
    ensure(prior==set(group) and len(prior)==84,'disjoint')
    print('Provisional, observed before session closure. Comparison to frozen 17.58 multiplier.')
    for k,row in enumerate(summaries):
        if not row:continue
        vals=np.mean(row,axis=0)
        print(f.CAM[k],len(row),'mean MB,seconds,Canny count',np.round(vals,2).tolist(),
              'proxy MB',round(front[k]*17.58,2),'ratio',round(vals[0]/front[k],3))
if __name__=='__main__':report()
