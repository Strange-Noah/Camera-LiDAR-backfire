"""Fixed states. Blind estimates use D. Truth is read only by measurement sections."""
from geometry import *
from plan import ANCHOR
from oracle_screen import study,anchor_controls,evaluate

def hold_metric(s,start,errors,e0):
    m=evaluate(s,errors)
    m['hold_error']=e0 if m['winner'] is None or start>=s.max() else m['error']
    m['hit']=bool(m['error'] is not None and m['error']<=1+1e-8)
    m['rank_nearest']=int(1+(s>s[errors.argmin()]).sum()) if m['winner'] is not None else None
    return m

def split_diag(x,ids,z):
    answer={}
    for k,v in x.items():
        groups=np.array_split(np.lexsort((ids,v)),10)
        answer[k]=[None if not len(ix) else [len(ix),float(abs(z[ix]).mean()),
            float(np.maximum(z[ix],0).mean()),float(np.maximum(-z[ix],0).mean()),
            float(z[ix].mean())] for ix in groups]
    return answer

def run_static(frames,t,G,i,event,cal,tick,anchor=ANCHOR):
    db,dc=bounds(t,D)
    hb,hc=bounds(t,H)
    insist(len(hb)>1 and len(db)>1,'empty bank')
    e0=float(dist(t,G)); errors=dist(G,hb)
    wrong=np.flatnonzero(errors>1+1e-8)
    hist=[]; windows=[]; old_peaks=[]
    records=[]
    for j,f in enumerate(frames):
        tick()
        tic=perf_counter()
        ix=f.visible(t)
        item=dict(frame=j,n=len(ix))
        records.append(item)
        if len(ix)==0:
            hist.append(None);windows.append(None);old_peaks.append(None)
            item['status']='no_points'
            if j==anchor and event==0 and cal is not None:
                item['study']=study(f,G,t,hb,f.matrix(hb),None,
                    {k:None for k in ('A','B','now','past')},cal,tick)
            continue
        x=f.matrix(db,ix)
        full=f.matrix(hb) if j==anchor and event==0 else None
        test=full[ix] if full is not None else f.matrix(hb,ix)
        item['bank_s']=perf_counter()-tic
        ids=f.ids[ix]
        init=f.h(t,ix)
        weights=dict(all=np.ones(len(ix)),random=random_mask(len(ix),[20261219,1,i,j,event]))
        local,_=bounds(t,R.from_rotvec(B[:7]))
        weights['local']=pick(np.std(f.matrix(local,ix),axis=1),ids)
        ps=peaks(db,x.sum(axis=0))
        criteria={}
        for label,sub in [('near',x[:,dc<56]),('wide',x[:,dc>=56]),('peaks',x[:,ps])]:
            if sub.shape[1]>1:
                for k,v in enumerate(scores(sub).T,1):
                    criteria[label+str(k)]=v
                    weights[label+str(k)]=pick(v,ids)
        cuts=split(f,t,ix)
        refs=[estimate(db,x[c]) for c in cuts]
        now=estimate(db,x)
        prior=previous(hist)
        item.update(status='ok',peaks=ps,group_sizes=list(map(len,cuts)),
                    history_n=sum(r is not None for r in hist[-5:]))
        hist.append(now)
        for name in ['self','cross']:
            weights[name]=group_weights(f,ix,cuts,refs,name=='cross')
        for name,Z in [('current',now),('past',prior if prior is not None else now)]:
            weights[name]=normalize(strength(f,Z,ix))
        scoresH={k:None if w is None else w@test for k,w in weights.items()}
        starts={k:float(w@init) for k,w in weights.items() if w is not None}
        row=scoresH['all']/len(ix)
        windows.append(row)
        pool=[v for v in windows[-5:] if v is not None]
        winners={k:combine(k,hb,pool) for k in TIME}
        # Everything below is evaluation. No label-dependent choice can update an online state.
        item['methods']={k:None if v is None else hold_metric(v,starts[k],errors,e0) for k,v in scoresH.items()}
        item['temporal']={k:None if v is None else float(errors[v]) for k,v in winners.items()}
        item['reference']={k:None if z is None else dict(direct=float(dist(z,G)),
            projected=float(errors[dist(z,hb).argmin()])) for k,z in
            zip(('A','B','current','past'),[*refs,now,prior])}
        q=int(wrong[row[wrong].argmax()]) if len(wrong) and winner(row) is not None else None
        old_peaks.append(q)
        item['false_peak']=q
        prev=[a for a in old_peaks[-5:] if a is not None]
        if len(prev)>1:
            item['false_peak_repeat']=float(np.mean(dist(hb[prev[0]],hb[prev[1:]])<=1+1e-8))
        if len(windows)>1 and windows[-2] is not None and np.ptp(windows[-2]) and np.ptp(row):
            item['rank_corr']=float(np.corrcoef(rankdata(row),rankdata(windows[-2]))[0,1])
        if q is not None and errors.min()<=1+1e-8:
            z=test[:,errors.argmin()]-test[:,q]
            item['deciles']=split_diag(criteria,ids,z)
            item['mean_over_wrong']=split_diag(criteria,ids,test[:,errors.argmin()]-test[:,wrong].mean(axis=1))
        if j==anchor and cal is not None:
            if event==0:
                bad=next((db[k] for k in ps if dist(G,db[k])>1+1e-8),None)
                item['study']=study(f,G,t,hb,full,bad,dict(A=refs[0],B=refs[1],now=now,past=prior),cal,tick)
            item['paired']=anchor_controls(f,G,ix,cuts,refs,now,prior,test,errors,cal,tick)
        item['total_s']=perf_counter()-tic
    return dict(start_error=e0,covered1=bool(errors.min()<=1+1e-8),nearest=float(errors.min()),
                H=len(hb),D=len(db),records=records)
