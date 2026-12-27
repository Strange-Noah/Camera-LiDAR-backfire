"""Summarize the engineering-only trace. No calibrated pose or labels sent to observation workers."""
from pathlib import Path
import json,numpy as np
from collections import Counter
import control as c,pressure_host as h
from trace_host import TAG
from cloudio import ensure,digest,enc
from prepare_v import CAM
def histogram(x):
    return np.bincount(np.minimum(3,x),minlength=4).tolist()
def count(x):return int(np.count_nonzero(x))
def distribution(x):
    return dict(total=int(x.sum()),median=float(np.median(x)),p90=float(np.percentile(x,90)),zero=count(x==0),below_three=count(x<3))
def per_mode(a,mode,full):
    f=np.array([r[mode][0] for r in a])
    S,T,cap,v,vcap,pool,peak,n,s,g0,v0,m0,how,moved=np.asarray([r[mode][1:] for r in a]).T
    passed=(f=='ok')
    stat=dict(n=len(f),failure=dict(Counter(f.tolist())),eligible=count(n>=3),released=count(passed),
        any_src_below=count(S<3),any_target_below=count(T<3),capacity_below=count(cap<3),
        visible_capacity_below=count(vcap<3),visible_below=count(v<3),positive_hist=histogram(n),
        at_identity_hist=histogram(g0),at_identity_vis=histogram(v0),at_identity_matched=histogram(m0),
        max_visible_hist=histogram(v),union_hist=histogram(pool),max_raw_hist=histogram(peak),winner_hist=histogram(s),
        evidence_hypotheses=int(how.sum()),moved=int(moved.sum()))
    if full and mode==0:
        k=np.array([r[3][0] for r in a])
        cand=np.array([r[3][10] for r in a])
        noextras=k==1
        stat.update(only_identity=count(noextras),only_identity_with_capacity=count(noextras&(vcap>=3)),
            anchor_ge3=count(g0>=3),more_than_anchor=count(n>g0),
            raw_without_group_hist=histogram(cand),raw_three_lost_grouping=count((cand>=3)&(n<3)),
            max_no_anchor=count((g0<3)&(n>=3)))
    return stat
def calc(data,full):
    a=[o[-1] for o in data]
    out={m:per_mode(a,i,full) for i,m in enumerate(['V2','V3','V3CP'])}
    vals=np.array([z[4] for z in a])
    names='raw_lines entering full_length valid entering_groups full_length_groups valid_groups E E_in E_directed_in canny lines target_groups'.split()
    out['anchor']={name:distribution(x) for name,x in zip(names,vals.T,strict=True)}
    ok=(vals[:,6]>=3)&(vals[:,12]>=3)
    tiny=vals[:,6]<3;img=vals[:,12]<3
    at=np.asarray([z[0][10] for z in a])
    raw=np.asarray([z[0][12] for z in a])
    out['anchor_funnel']=dict(n=len(a),before_below3=count(vals[:,4]<3),
        angular_loss=count((vals[:,4]>=3)&(vals[:,5]<3)),clipping_loss=count((vals[:,5]>=3)&tiny),
        src_only=count(tiny&~img),img_only=count(~tiny&img),both=count(tiny&img),capacity=count(ok),
        support_hist=histogram(at[ok]),raw_hist=histogram(raw[ok]),
        assigned_hist=histogram(at),eligible=count(at>=3))
    out['families']=np.array([z[5] for z in a]).sum(0).tolist()
    out['criteria']=np.array([z[6] for z in a]).sum(0).tolist()
    out['contrast']=np.array([z[7] for z in a]).sum(0).tolist()
    out['nominations']=np.array([z[8][3:] for z in a]).sum(0).tolist()
    out['proposal']={name:distribution(x) for name,x in zip('current window local_bins cross_bins source_slots pairs nominated_sources nominated_targets sources any_raw max_raw group0 max_group'.split(),
        np.array([z[3] for z in a]).T,strict=True)}
    pr=np.asarray([z[3] for z in a])
    base=np.asarray([z[0][1:] for z in a])
    # anchor-only candidate set vs. actual additional proposals.
    room=(base[:,4]>=3)
    initial=(vals[:,6]>=3)&(vals[:,12]>=3)
    counts={}
    for name,q in [('all',pr[:,0]>0),('capacity',room),('anchor_capacity',initial)]:
        single=(pr[:,0]==1)&q
        enough=(pr[:,6]>=2)&(pr[:,7]>=2)
        counts[name]=dict(n=count(q),only_identity=count(single),
            insufficient_nominations=count(single&~enough),no_pair_survived=count(single&enough&(pr[:,2]==0)),
            identity_collision=count(single&enough&(pr[:,2]>0)),
            single_supported=histogram(base[single,7]),extra_supported=histogram(base[q&~single,7]),
            empty_window=count(q&(pr[:,1]==1)))
    out['proposal_access']=counts
    out['trajectory_any']={name:len({(i,j) for i,j,t,ch,cond,z in data if z[m][0]=='ok'}) for m,name in enumerate(['V2','V3','V3CP'])}
    return out
def aggregate(r,plans):
    collection=[];keys=set()
    for row in r['reports']:
        i,j=row['i'],row['j']
        name,label,_=plans[i][j]
        label='0.5' if label.startswith('0.5') else '5' if label.startswith('5') else label
        for t,a in enumerate(row['frames']):
            ensure((i,j,t) not in keys,'duplicate')
            keys.add((i,j,t));collection.append((i,j,t,name,label,a))
    ensure(len(keys)==6720,'population')
    def group(u):return calc(u,True)
    z=[u for u in collection if u[4]=='zero']
    ensure(len(z)==480 and len(set((u[0],u[3],u[2]) for u in z))==480,'observations')
    data={'all':group(collection),'scene':[group([v for v in collection if v[0]==i]) for i in [0,1]],
          'camera':{cam:group([v for v in collection if v[3]==cam]) for cam in CAM},
          'zero_scene':[group([v for v in z if v[0]==i]) for i in [0,1]],
          'zero_camera':{cam:group([v for v in z if v[3]==cam]) for cam in CAM},
          'init':{m:group([v for v in collection if v[4]==m]) for m in ['original','zero','0.5','5']},
          'zero_per_view':[{cam:group([v for v in z if v[0]==i and v[3]==cam]) for cam in CAM} for i in [0,1]]}
    # A grouped identity vote is present in every local pool under the same anchor.
    # The sum of local counts must be exactly the window count at this one rotation.
    rows=sorted(z,key=lambda u:u[:3]);prev={};hist=Counter()
    for i,j,t,ch,label,a in rows:
        counts=prev.setdefault((i,j),[]);counts.append(a[0][10]);w=counts[-5:]
        ensure(sum(w)==a[1][10],'identity window')
        if sum(w)>=3:
            hist['hits']+=1
            hist['no_single_frame_three']+=int(max(w)<3)
            hist['every_frame_at_most_one']+=int(max(w)<2)
            hist['no_current']+=int(w[-1]==0)
    data['zero_identity_window']=dict(hist)
    data['qa']=dict(events=len(collection),zero_observations=len(z),episodes=len(r['reports']),wall=r['wall'],verified_original_sha256=digest(enc(r)))
    return data
def main():
    c.connect();r=c.receipt(TAG)
    entry=json.loads(c.get(c.ref(TAG)+'accepted.json'))
    ensure(entry['receipt']==digest(enc(r)) and entry['retired'],'private acceptance')
    data=c.receipt(h.P0)
    d=aggregate(r,[h.plan(data,i) for i in (0,1)])
    prior=json.loads(Path(__file__).with_name('pressure.json').read_text())
    for o,s in zip(d['scene'],prior['scenes']):
        for k,name in [('V2','V2'),('V3','V3'),('V3CP','V3-current-pool')]:
            v=o[k]
            ensure(sum(v['failure'].values())==v['n']==3360,'counts')
            ensure(v['released']==s['reasons'][name+'.ok'] and v['failure']['margin']==s['reasons'][name+'.margin'],'decisions')
        ensure(o['proposal']['sources']['total']==s['volume']['sources'],'sources')
    for key in ['all','scene','init','zero_camera','zero_scene','camera','zero_per_view']:
        obj=d[key]
        if key=='all':obj=[obj]
        if key=='zero_per_view':obj=[t for cam in obj for t in cam.values()]
        if isinstance(obj,dict):obj=list(obj.values())
        for q in obj:
            ensure(q['nominations'][1]==q['criteria'][7] and q['contrast'][0]==q['anchor']['valid']['total'],'identity')
            ensure(q['V2']['at_identity_hist']==q['anchor_funnel']['assigned_hist'],'anchor')
    out=Path(__file__).with_name('sparsity.json')
    out.write_text(json.dumps(d,sort_keys=True,ensure_ascii=False,separators=(",",":"))+'\n')
    print(out.name,digest(out.read_bytes()),out.stat().st_size)
if __name__=='__main__':main()
