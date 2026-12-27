"""Post-hoc counts only. Per-image fractions use all inputs, including empty frames."""
import numpy as np
from pathlib import Path
from collections import Counter
import json
import control as c, pressure_host as h
from cloudio import ensure,enc,digest
from flow_host import TAG
modes=['frozen','append_DI','append_LSD','append_both','remove_post_lengths','append_DI_no_post_lengths','append_both_no_post_lengths']
def hist(v):return np.bincount(np.minimum(v,3),minlength=4).tolist()
def calc(q):
    X=np.array([a[-1][0] for a in q]);Y=np.array([a[-1][1] for a in q])
    labels=['base','pair','triple','residual','rings']
    d=dict(n=len(X),rejected_support={name:dict(zip(['projecting','after_lengths','matched_original_img','matched_extended_img','matched_without_lengths'],r))
        for name,r in zip(labels,Y.sum(0).tolist())})
    for i,m in enumerate(modes):
        eligible,groups,sources,edges,assigned=X[:,i].T
        ensure(np.all(assigned>=X[:,0,-1]),'non-monotone')
        d[m]=dict(eligible=int(eligible.sum()),groups=hist(groups),source_hits=int(sources.sum()),edges=int(edges.sum()),assigned=int(assigned.sum()),
            assignment_hist=hist(assigned),additional_one=int(((assigned>0)&(X[:,0,-1]==0)).sum()),
            additional_three=int(((assigned>=3)&(X[:,0,-1]<3)).sum()))
    return d
def build(raw,plans):
    by=[];scans=[];imgs=[]
    for i,t,stage,views in raw['reports']:
        scans.append((i,t,stage))
        ensure(len(views)==6,'camera coverage')
        for k,(image,v) in enumerate(views):
            imgs.append((i,t,k,image));ensure(len(v)==14,'episode coverage')
            for j,r in enumerate(v):
                name,cond,_=plans[i][14*k+j]
                init='5' if cond.startswith('5') else '0.5' if cond.startswith('0.5') else cond
                by.append((i,t,k,name,init,cond,r))
    ensure(len(set(x[:3]+(x[5],) for x in by))==len(by)==6720,'population')
    def population(i):
        L=[r[2] for r in scans if i<0 or r[0]==i];P=[r[-1] for r in imgs if i<0 or r[0]==i]
        T=[sum([Counter(r[j]) for r in L],Counter()) for j in [0,1]]
        out=dict(D=dict(T[0]),I=dict(T[1]),together=dict(T[0]+T[1]),nscan=len(L),nimages=len(P),
                 detectors=dict(zip(['LSD','LSD_kept','LSD_short','H_fixed'],np.array(P).sum(0).tolist())))
        return out
    z=[r for r in by if r[4]=='zero']
    d=dict(extraction=population(-1),scene_extraction=[population(i) for i in range(2)],
        by_condition={m:calc([r for r in by if r[4]==m]) for m in ['zero','original','0.5','5']},
        by_scene=[{m:calc([r for r in by if r[0]==i and r[4]==m]) for m in ['zero','5']} for i in range(2)],
        zero_camera={name:calc([r for r in z if r[3]==name]) for name in c.CAM})
    # Each physical image contributes once at zero and six times at each controlled nonzero magnitude.
    for cond in ['0.5','5']:
        v=np.array([[row[0] for i,t,k,n,b,lab,row in by if (i,t,k,b)==(s[0],s[1],s[2],cond)] for s in z])
        ensure(v.shape==(480,6,len(modes),5),'axis pairing')
        q=np.array([r[-1][0] for r in z])
        d['by_condition'][cond]['paired_support']=dict()
        for a,m in enumerate(modes):
            good=q[:,a,-1]>=3;bad=(v[:,:,a,-1]>=3).sum(1)
            d['by_condition'][cond]['paired_support'][m]=dict(zero_only_count=int((good&(bad==0)).sum()),
                 any_off_count=int((bad>0).sum()),both_count=int((good&(bad>0)).sum()),
                 zero_minus_off_pp=100*(float(good.mean())-float(bad.mean())/6))
    return d
def main():
    c.connect()
    root=Path(__file__).parent
    old=json.loads((root/'sparsity.json').read_text());r=c.receipt(TAG);p=c.receipt(h.P0)
    d=build(r,[h.plan(p,i) for i in (0,1)])
    for cond,block in d['by_condition'].items():
        orig=old['init'][cond]
        a=block['frozen']
        ensure(a['assignment_hist']==orig['anchor_funnel']['assigned_hist'],'assignment hist')
        ensure([a['eligible'],a['source_hits'],a['edges']]==[orig['contrast'][0],orig['criteria'][-1],orig['nominations'][0]],'frozen geometry')
    for key,v in d['zero_camera'].items():ensure(v['frozen']['assignment_hist']==old['zero_camera'][key]['anchor_funnel']['assigned_hist'],'cam')
    pre=c.ref(TAG)
    keys=[x['Key'][len(pre):] for x in c.s.list_objects_v2(Bucket=c.B,Prefix=pre)['Contents']]
    ensure('temporary.grant' not in keys,'active')
    d.update(runtime_seconds=r['seconds'],tag=TAG,sha256={k:digest(c.get(pre+k)) for k in keys})
    ensure(d['sha256']['spec.json']==r['spec'] and d['sha256']['receipt.json']==digest(enc(r)),'spec')
    (root/'extraction.json').write_text(json.dumps(d,sort_keys=True,indent=1)+'\n')
    print('all original histograms matched',r['seconds'],d['sha256']['receipt.json'])
if __name__=='__main__':main()
