"""Generate the P1 engineering summary from trusted receipts. No pose labels joined to predictions."""
from collections import Counter
from cloudio import ensure,digest,enc
import control as c
import pressure_host as h
import json,sys,numpy as np
from pathlib import Path
from prepare_v import CAM
from concurrent.futures import ThreadPoolExecutor
from verify_cloud import TAG
def pct(x):
    v=np.asarray(x)
    return dict(N=v.size,median=float(np.median(v)),p90=float(np.percentile(v,90)),mean=float(v.mean()),maximum=float(v.max()))
def performance(x):
    t=np.array([a['times'] for a in x])[:,:,4]*1000
    return dict(trajectory_seconds=pct([v['wall'] for v in x]),trajectory_bytes=pct([v['bytes'] for v in x]),
        first_4_ms=pct(t[:,:4]),last_5_ms=pct(t[:,35:]),all_ms=pct(t))
def summarize(data,i,fr,r,y=None):
    p=h.plan(data,i);logs=r['reports']
    pop={};names={}
    for j,(name,event,_) in p.items():
        k='0.5' if event.startswith('0.5') else '5' if event.startswith('5') else event
        pop[j]=k;names[j]=name
    def group(L):
        ids=set(L);z=[t for t in logs if t['j'] in ids]
        q=np.asarray([a['counts'] for a in z])
        reasons=sum((Counter(t['reason']) for t in z),Counter())
        d=dict(**performance(z),reasons=dict(reasons),frames=len(z)*40,leader_candidates=pct(q[:,:,0]),active_sources=pct(q[:,:,5]),
               image_lines=pct(q[:,:,6]),V3_new=reasons['V3.ok'],V2_new=reasons['V2.ok'],V0_new=reasons['V0.ok'],
               V1G_new=reasons['V1G.ok'],V1_new=reasons['V1.ok'])
        if y:
            aux=[t for t in y['reports'] if t['i']==i and t['j'] in ids]
            a=np.array([o['counts'] for o in aux])
            ensure(a.shape==(len(z),40,35),'audit shape')
            fields='source_evaluations outside short unmatched matched admissible retained_rejects'.split()
            for level in ['eligible','primitive','grouped']:
                fields.extend(level+'_'+ch for ch in ('DL','DH','PL','PH','IL','IH'))
            fields.extend('peaks V3_leader_support V3_current_support intersection union only_history V2_reranked V3_changed_leader V3_published V3_moved'.split())
            d['audit']=dict(zip(fields,a.sum((0,1)).tolist()))
            d['tracks']=dict(episodes=len(z),V2_any=sum(r['reason'].get('V2.ok',0)>0 for r in z),
                V3_any=int(np.any(a[:,:,33],1).sum()),V3_changed=int(np.any(a[:,:,34],1).sum()),
                V3_current=int(np.any(a[:,:,33]*(1-a[:,:,30]),1).sum()))
            d['V3_publish_history_only']=int((a[:,:,30]*a[:,:,33]).sum())
            ensure(int(a[:,:,33].sum())==d['V3_new'],'publication')
            ensure(int(a[:,:,5].sum())==int(q[:,:,4].sum()),'support')
            ensure(int(a[:,:,5:7].sum())==int(q[:,:,3].sum()),'records')
            ensure(a[:,:,1:5].sum()==a[:,:,0].sum(),'census')
        return d
    a=group(p)
    total=np.array([v['counts'] for v in logs]).sum((0,1)).tolist()
    a['volume']=dict(zip('rotations observation_hypotheses unique_evaluated records admissible sources lines'.split(),total))
    a.update(camera={name:group(j for j,v in names.items() if v==name) for name in CAM},
        initial={k:group(j for j,v in pop.items() if v==k) for k in sorted(set(pop.values()))})
    a.update(wall=r['wall'],reverse_read=r['independent_wall'],bytes=sum(v['bytes'] for v in logs),
        losers=sum(v['recheck']['loser'] for v in logs),states=sum(v['recheck']['states'] for v in logs),
        stage_s={name:sum(v[name] for v in logs) for name in ['load','view','compute','codec','write','read','replay','cpu','wall']},
        timed_mean_ms=dict(zip(['propose','score_and_assign','rank_and_refine','encode','total'],
          (1000*np.array([t['times'] for t in logs]).mean((0,1))).tolist())),
        peak_memory=int(r['final']['limits']['memory.peak']),free_start=r['initial']['space'],free_finish=r['final']['space'],
        raw_wall=sum(k['wall'] for k in fr['shards'][i]),feature_bytes=sum(k['blob']['bytes'] for k in fr['shards'][i]),
        front_medians=[np.median(k['counts'],axis=0).tolist() for k in fr['shards'][i]])
    return a
def manifest(tags):
    rows=[];span={};receipts={}
    for tag in tags:
        p=c.ref(tag);r=c.receipt(tag);receipts[tag]=r
        raw=c.s.list_objects_v2(Bucket=c.B,Prefix=p)
        ensure(not raw['IsTruncated'],'pages')
        meta={o['Key'][len(p):]:o for o in raw['Contents']}
        ensure('temporary.grant' not in meta,'retirement')
        span[tag]=(meta['heartbeat.json']['LastModified']-meta['spec.json']['LastModified']).total_seconds()
        expected={}
        for v in r.get('reports',[]):
            if tag.startswith('v01-cpu'):
                expected['episodes/%03d.parquet'%v['j']]=(v['sha256'],v['bytes'])
                j=enc(v);expected['journal/%03d.json'%v['j']]=(digest(j),len(j))
        if tag==h.FRONT:
            for i,sh in enumerate(r['shards']):
                for k,v in enumerate(sh):expected['front/%d/%d.npz.zst'%(i,k)]=(v['blob']['sha256'],v['blob']['bytes'])
        def verify(k):
            if k in expected and not k.startswith('journal/'):sha,n=expected[k]
            else:
                b=c.get(p+k);sha,n=digest(b),len(b)
                if k in expected:ensure((sha,n)==expected[k],'journal readback')
            ensure(n==meta[k]['Size'],'size')
            return [tag,k,n,sha]
        with ThreadPoolExecutor(8) as pool:rows+=list(pool.map(verify,sorted(meta)))
        ensure(set(expected)<=set(meta),'keys')
        print('verified',tag,len(meta),flush=True)
    return receipts,rows,span
def main():
    c.connect()
    tags=[h.P0,h.FRONT,'v01-cpu0-1228a','v01-cpu1-1228a',TAG]
    rr,rows,span=manifest(tags)
    fr=rr[h.FRONT];ck=rr[TAG]
    data=dict(version=fr['version'],spec_to_last_heartbeat_seconds=span,front_seconds=fr['wall'],verify_seconds=ck['wall'],
           scenes=[summarize(rr[h.P0],i,fr,rr[tags[i+2]],ck) for i in [0,1]],objects=len(rows),archived_bytes=sum(v[2] for v in rows))
    for o,b in [('pressure.json',json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n'),
                ('objects.tsv','shard\tobject\tbytes\tsha256\n'+''.join('\t'.join(map(str,row))+'\n' for row in rows))]:
        Path(__file__).with_name(o).write_text(b)
        print(o,digest(b.encode()))
if __name__=='__main__':main()
