"""Read-only d28a planning estimate from sizes and blind journals, no evaluation inputs.
Usage in the d28a runtime: python vote_capacity.py. Decimal MB, GB and TB.
No images or prediction payloads are fetched. Only the first six ordered journals
of the first regular batch and the two accepted formal Fit manifests calibrate it.
"""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import formal as f
import gateway as g
from cloudio import enc,digest,ensure
def prefix(t):return g.ref('v02-'+t+'-d28a')
def read(k):return json.loads(g.get(k))
def sizes(items):return np.array([v['blob']['bytes']/1e6 for v in items[:6]])
def length(v):
    return v['bytes'] if 'bytes' in v else sum(x['bytes'] for x in v['parts'])
def group(v):return 'night' if v['night'] else 'rain' if v['rain'] else 'day'
def report():
    g.connect()
    plan=prefix('plan')
    with ThreadPoolExecutor(6) as pool:
        m,M,fix0,fix1,arc,a,b=list(pool.map(read,[prefix('meta')+'receipt.json',plan+'matrix.json',
            plan+'fit-final-0.json',plan+'fit-final-1.json',prefix('arc06')+'receipt.json',
            prefix('s000b00')+'spec.json',prefix('s000b00')+'expected.json']))
    ensure(digest(enc(m))==f.META_SHA and digest(enc(b))==a['expected'],'source manifest')
    pop=m['population'];first=M['order'][0]
    ensure(len(pop)==138 and len(f.matrix(pop))==10872 and M['task_hash']==digest(enc(f.matrix(pop))),'population')
    ensure(g.accepted('v02-arc06-d28a')==arc,'front verification')
    fronts={s:sizes(row) for s,row in arc['scenes'].items()}
    records=[];fit_bytes=0
    import fit_resume as fit
    for i,t in enumerate((fix0,fix1)):
        front=fit.prior('v02-front%d-d28a'%i,f.FIT_REV if i else fit.BASE)
        s,=[s for s,w in m['inputs'].items() if set(t)==set(w['tasks'])]
        cam=m['inputs'][s]['tasks']
        fronts[s]=sizes(front['blobs'])
        for u,x in t.items():
            records.append((fronts[s][cam[u]],length(x)/1e6));fit_bytes+=length(x)
        ensure(len(t)==84,'Fit')
        print('Fit',i,group(pop[s]),round(fronts[s].sum(),3),'MB camera front',round(sum(length(x) for x in t.values())/1e9,4),'GB predictions')
    with ThreadPoolExecutor(6) as pool:
        journals=list(pool.map(read,[prefix('s000b00')+'journal/'+u+'.json' for u in b['episodes'][:6]]))
    for u,j in zip(b['episodes'],journals):
        ensure(j['spec']==digest(enc(a)) and j['uid']==u and j['states']==320 and
               m['inputs'][first]['tasks'][u]==0 and j['bytes']==sum(v['bytes'] for v in j['parts']),'journal')
        records.append((fronts[first][0],j['bytes']/1e6))
    totals=np.array([np.sum(j['counts'],axis=0) for j in journals])
    amounts=np.array([v['bytes'] for v in journals])
    print('first six front GB',amounts.sum()/1e9,'hypotheses,weak,old,expanded,canny',totals.mean(0))
    print('Canny rows min/max',totals[:,-1].min(),totals[:,-1].max(),'mean uncompressed GB',totals[:,-1].mean()*40/1e9)
    def scale(rows):
        x,y=np.array(rows).sum(axis=0)
        return y/x
    print('ratios by scene',*[round(scale(r),3) for r in [records[:84],records[84:168],records[168:],records]])
    print('constant Fit TB',fit_bytes/168*10872/1e12,'constant dense front TB',amounts.mean()*10872/1e12)
    # Divide by frame count before pooling. Restore each scene's actual frame count and number of initializations.
    def proxy(omit=None,split=True):
        total=0.
        for s,v in pop.items():
            if s in fronts and v['log']!=omit:
                size=fronts[s].sum()
            else:
                rows=[x.sum()/pop[q]['frames'] for q,x in fronts.items()
                      if (not split or group(pop[q])==group(v)) and pop[q]['log']!=omit]
                if not rows:return None
                size=np.mean(rows)*v['frames']
            total+=size*(13 if v['split']=='extension' else 14)
        return total
    for c in ('night','rain','day'):
        ids=[s for s in fronts if group(pop[s])==c]
        print(c,'total/observed/logs/mean camera MB',sum(group(x)==c for x in pop.values()),len(ids),
              len(set(pop[s]['log'] for s in ids)),round(np.mean([fronts[s].sum() for s in ids]),3))
    print('camera front MB mean',round(np.mean([v.sum() for v in fronts.values()]),3))
    print('TB raw pooled, stratified',*[round(proxy(split=s)*scale(records)/1e6,3) for s in (False,True)])
    estimates=[x*scale(records)/1e6 for k in sorted({pop[s]['log'] for s in fronts}) if (x:=proxy(k))]
    print('TB vary proxy by dropping a log where stratum remains',min(estimates),max(estimates))
    print('TB vary multiplier at fixed stratification',*[round(proxy()*scale(r)/1e6,3) for r in (records[:84],records[84:168],records[168:])])
    print('Not a confidence interval. Only one night log and one dense front camera.')
if __name__=='__main__':report()
