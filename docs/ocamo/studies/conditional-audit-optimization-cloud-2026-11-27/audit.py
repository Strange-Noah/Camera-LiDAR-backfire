"""Bounded second audit of the frozen Conditional OCaMo implementation."""
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
TRAIN=HERE.parent/'conditional-ocamo-training-2026-11-27'
sys.path.insert(0,str(TRAIN))
from train import load,make,preproc,normalize,setup,standardize
from data import ARCH,ROW,RAD,CON,inputs
from model import project,reduce,components

SEED=262711
BETA=torch.tensor(load('frozen.json')['calibration']['beta'],dtype=torch.double)
SA,SC=normalize()
RAD_C=torch.tensor(RAD[CON])[:,None]
SCALE=torch.cat((SA,SC)).repeat_interleave(13)
FLOOR=1e-8


def pack(row,n):
    folder=ARCH/row['scene']/row['camera']
    z=[];y=[]; coeff=[]; full=[]; uniform=[]; oracle=[];ids=[]
    for token in row['tokens'][:n]:
        with np.load(folder/(token+'.npz'),allow_pickle=False) as p:
            raw,names=inputs(p)
            assert names==load('preprocessing.json')['names']
            assert p['conditions'].tolist()==[row['condition']]
            k=p['feature_id'];assert len(k)==len(np.unique(k))
            w=p['weights'][ROW];d=p['delta']
            assert len(w)==len(k)==len(raw)==d.shape[-1] and abs(w.sum()-len(w))<1e-5
            a=(d[CON,0:26:2]-d[CON,1:26:2])/(2*RAD[CON,None,None])
            c=(d[CON,0:26:2]+d[CON,1:26:2])/RAD[CON,None,None]**2
            z.append(raw);y.append(w);ids.append(k)
            coeff.append(np.concatenate((a,c),axis=0).reshape(78,-1).T)
            full.append(d)
            uniform.append(p['weighted_probe_loss_delta'][10]);oracle.append(p['weighted_probe_loss_delta'][ROW])
    return standardize(np.concatenate(z),preproc()),torch.tensor(np.concatenate(y)),torch.tensor(np.concatenate(coeff)),torch.tensor(list(map(len,y))),full,uniform,oracle,ids


def coefficient_sets(w,ac,n):
    sums=reduce(ac*w[:,None],n)
    frames=sums/n[:,None]
    ii=[i-1 for i in (5,10,20,40) if i<=len(n)] or [len(n)-1]
    prefix=sums.cumsum(0)[ii]/n.cumsum(0)[ii,None]
    return frames.reshape(-1,6,13),prefix.reshape(-1,6,13)


def objectives(w,ac,n,teacher,strength):
    f,p=coefficient_sets(w,ac,n)
    values=[]
    for x,y in ((f,teacher[0]),(p,teacher[1])):
        a,c=x[:,:3],x[:,3:]
        margin=c-2*a.abs()/RAD_C
        torch.testing.assert_close(margin,(c*RAD_C**2/2-RAD_C*a.abs())*2/RAD_C**2)
        margin_norm=margin/SC[:,None]
        tail=margin_norm[:,1:].reshape(len(x),-1)
        # Preserve the original finite bias budget at every radius.
        budget=math.radians(.01)*c.amin((-1,-2),keepdim=True).clamp_min(0)
        bias=((a.abs()-budget).relu()/SA[:,None]).square().mean()
        neg=tail.neg().relu().square().mean()
        low=.1*(torch.logsumexp(-tail/.1,dim=-1)-math.log(tail.shape[-1])).mean()
        floor=(strength-tail.mean(-1)).relu().square().mean()
        response=(((x-y)/torch.cat((SA,SC))[:,None]).square().sum(dim=1).mean()/3)
        old=(components(a,c,SA,SC)@BETA).mean()
        values.append(torch.stack((old,response,bias+neg,bias+neg-tail.mean(),bias+neg+low,
                                  bias+neg+low+floor)))
    return (values[0]+values[1])/2


NAMES=['frozen','oracle_response','negative_margin','mean_margin','tail_margin','tail_with_strength_floor']


def metrics(w,ns,full):
    rows=[]
    for d,x in zip(full,torch.split(w,ns.tolist())):
        rows.append(d@x.detach().numpy())
    ds=np.asarray(rows)
    answer={}
    for name,D in [('frame',ds/np.asarray(ns)[:,None,None]),('cumulative',ds.sum(0)[None]/int(ns.sum()))]:
        q=D[:,[i for i in range(7) if i not in CON],26:]
        r=RAD[[i for i in range(7) if i not in CON]]
        c=(q[...,::2]+q[...,1::2])/r[None,:,None]**2
        answer[name]=dict(wrong=float((q<-1e-7).mean()),weakest=float(c.min(-1).mean()),
                          positive_mean=float(c[c>1e-4].mean()) if (c>1e-4).any() else 0.)
    return answer


def redistribute(score,n):
    weights=project(score,n)
    assert float((reduce(weights,n)-n).abs().max())<1e-6
    return weights


def direct(start,ac,n,target,strength,index):
    w=start.detach()
    path=[]; station=0.
    step=100.
    for i in range(16):
        w=w.detach().requires_grad_(True)
        f=objectives(w,ac,n,target,strength)[index]
        g,=torch.autograd.grad(f,w)
        path.append(float(f.detach()))
        # Standardize the trial step by the RMS gradient, then backtrack.
        rate=step/max(float(g.square().mean().sqrt())*1e5,1e-8)
        with torch.no_grad():
            for _ in range(10):
                p=redistribute(w-rate*g,n)
                new=objectives(p,ac,n,target,strength)[index]
                if float(new)<=float(f.detach())+1e-13:break
                rate/=2
            else:break
            station=float((p-w).square().mean().sqrt())
        w=p
    return w.detach(),path,station


def audit_context(z,n):
    # Perturb context alone with feature embeddings and weights otherwise fixed.
    frozen=make('M2',preproc())
    cp=torch.load(TRAIN/'runs/M2-G/best.pt',weights_only=False,map_location='cpu')
    frozen.load_state_dict(cp['model'])
    with torch.no_grad():
        zz=z[:int(n[0])]; e=frozen.encoder(zz)
        h=e.mean(0,keepdim=True).expand_as(e)
        s=frozen.decoder(torch.cat((e,h),1)).flatten()
        altered=frozen.decoder(torch.cat((e,torch.zeros_like(h)),1)).flatten()
        q=redistribute(s.double(),n[:1]); p=redistribute(altered.double(),n[:1])
        assert float((q-redistribute(s.double()+2,n[:1])).abs().max())<2e-7
    interior=torch.tensor([-.1,.6,.2,1.3],dtype=torch.double,requires_grad=True)
    assert torch.autograd.gradcheck(lambda v:project(v,torch.tensor([4])),(interior,),eps=1e-5)
    x=torch.tensor([20.,-20.,-21.,-22.],dtype=torch.double,requires_grad=True)
    p0=project(x,torch.tensor([4]))
    grad,=torch.autograd.grad((p0*torch.arange(4)).sum(),x)
    # A direct projected step can leave an all-clamped point, whereas
    # score-space backpropagation on a stable plateau is exactly zero.
    recovered=project(p0.detach()+torch.tensor([-1.,1.,0.,0.]),torch.tensor([4]))
    assert int(((recovered>0)&(recovered<4)).sum())==2
    return dict(projection_gradcheck=True,direct_recovery_weight=recovered.tolist(),context_score_change_std=float((s-altered).std()),after_projection_change_rms=float((q-p).square().mean().sqrt()),
                saturated_control_gradient_norm=float(grad.norm()),saturated_control_weights=p0.detach().tolist())


def run():
    setup(2)
    rows=[r for r in load('association.json')['tracks'] if r['partition']=='train']
    subset=sorted(rows,key=lambda r:(r['scene'],r['camera']))
    chosen=[subset[0],next(r for r in subset if r['scene']!=subset[0]['scene'])]
    results=[];controls=[];fit=[];ctx=None
    for row in chosen:
        z,y,ac,n,full,uni,ora,ids=pack(row,40)
        u=torch.ones_like(y); target=coefficient_sets(y,ac,n)
        # A floor at zero is an absolute demonstrated feasible floor. Training
        # bias tolerance is preserved and margin terms use radii > 2 delta.
        # Use the weaker of zero and the observed Oracle mean after tolerance.
        margins=[((t[:,3:]-2*t[:,:3].abs()/RAD_C)/SC[:,None])[:,1:].mean((-1,-2)).min() for t in target]
        floor=max(0.,min(float(v) for v in margins)*.25)
        assert all(float(v)>=floor-1e-10 for v in margins),(floor,margins)
        m=make('M2',preproc())
        m.load_state_dict(torch.load(TRAIN/'runs/M2-G/best.pt',weights_only=False,map_location='cpu')['model'])
        with torch.no_grad(): learned=m(z,n)
        if ctx is None: ctx=audit_context(z,n)
        for expected,w in ((uni,u),(ora,y)):
            for d,v,answer in zip(full,torch.split(w,n.tolist()),expected):
                np.testing.assert_allclose(d@v.numpy()/len(v),answer,atol=2e-12)
        active=ac.square().sum(1).sqrt()
        def favour(sc):return redistribute(sc,n)
        exceptional={
          'zero_favouring':favour((active==0).double()*20),
          'weak_favouring':favour(torch.where(active>0,12-torch.log1p(active),0.)),
          'oracle_attenuated':.5*y+.5*favour((active==0).double()*20),
          'axis_concentration':favour((ac[:,39]/SC[0]).clamp(-10,10)*4),
          'bias_concentration':favour((ac[:,0]/SA[0]).clamp(-10,10)*4),
        }
        equivalent=y.clone()
        off=0;changes=0.
        for k in n:
            i=int(k);mask=active[off:off+i]==0
            piece=equivalent[off:off+i]
            before=piece[mask].clone()
            candidates=torch.nonzero(mask & (piece>.1) & (piece<3.9)).flatten()
            if len(candidates)>=2:
                piece[candidates[0]]+=.1
                piece[candidates[-1]]-=.1
                changes+=.2
            off+=i
        exceptional['construction_equivalent']=equivalent
        for label,w in dict(uniform=u,m2g=learned,oracle=y,**exceptional).items():
            controls.append(dict(scene=row['scene'],camera=row['camera'],case=label,
                loss=dict(zip(NAMES,objectives(w,ac,n,target,floor).detach().tolist())),
                geometry=metrics(w,n,full),zero_coefficient_weight_fraction=float(w[active==0].sum()/w.sum()),
                construction_equivalent_total_weight_change=changes if label=='construction_equivalent' else None))
        for idx,key in enumerate(NAMES):
            for start,w in [('uniform',u),('m2g',learned),('oracle',y)]:
                best,curve,station=direct(w,ac,n,target,floor,idx)
                loss=objectives(best,ac,n,target,floor)
                assert float(loss[idx])<=curve[0]+1e-11
                results.append(dict(scene=row['scene'],camera=row['camera'],objective=key,start=start,
                      raw=dict(zip(NAMES,loss.tolist())),initial=curve[0],curve=curve,final_update_rms=station,
                      floor=floor,geometry=metrics(best,n,full)))
            print('direct',row['scene'][:8],key,flush=True)
        del z,y,ac,n,full,uni,ora,ids
    (HERE/'line-a.json').write_text(json.dumps(dict(trajectories=[{k:r[k] for k in ('scene','camera')} for r in chosen],
       context=ctx,reverse_controls=controls,direct=results),indent=2)+'\n')

if __name__=='__main__':run()
