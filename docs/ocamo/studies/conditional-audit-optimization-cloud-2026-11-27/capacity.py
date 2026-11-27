"""Limited capacity and scene-held-out descriptor tests for the second audit."""
from audit import *


class Wider(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))

    def forward(self,z,n):
        return project(self.net(z).flatten(),n)


def fits(row):
    out=[]
    for length in (1,5,40):
        z,y,ac,n,full,*_=pack(row,length)
        target=coefficient_sets(y,ac,n)
        sensitivity=((ac/SCALE).square().mean(1)).sqrt()
        top=sensitivity>=torch.quantile(sensitivity,.99)
        for form in ('M2','wider','feature_id'):
            for objective in ('weight','response'):
                torch.manual_seed(SEED)
                if form=='feature_id':
                    m=nn.Parameter(torch.ones_like(y));params=[m]
                    predict=lambda:project(m,n)
                else:
                    m=make('M2',preproc()) if form=='M2' else Wider(z.shape[1])
                    params=m.parameters();predict=lambda:m(z,n)
                opt=torch.optim.Adam(params,lr=.06 if form=='feature_id' else .002)
                history=[]
                def measure(w):
                    e=w-y
                    f,p=coefficient_sets(w,ac,n)
                    scale=torch.cat((SA,SC))[:,None]
                    r=(((f-target[0])/scale).square().mean()+((p-target[1])/scale).square().mean())
                    mse=(reduce(e.square(),n)/n).mean()
                    return r,mse,dict(response=float(r.detach()),weight_mse=float(mse.detach()),
                        weight_mae=float(e.detach().abs().mean()),sensitive_mae=float(e.detach()[top].abs().mean()),
                        zero=float((w<=2e-7).double().mean()),cap=float((w>=4-2e-7).double().mean()))
                for i in range(25):
                    opt.zero_grad()
                    loss_w= predict()
                    r,w,d=measure(loss_w)
                    if i in (0,4,9,19):history.append(dict(step=i,**d))
                    (r if objective=='response' else w).backward()
                    opt.step()
                with torch.no_grad():
                    result=predict()
                    _,_,end=measure(result)
                history.append(dict(step=25,**end))
                out.append(dict(frames=length,model=form,objective=objective,steps=25,history=history,
                                geometry=metrics(result,n,full)))
        print('capacity',length,flush=True)
    return out


def descriptor_samples(rows):
    rng=np.random.default_rng(SEED)
    fields=[]
    for row in rows:
        folder=ARCH/row['scene']/row['camera']
        for i in (5,15,25,35):
            with np.load(folder/(row['tokens'][i]+'.npz'),allow_pickle=False) as p:
                z,_=inputs(p)
                d=p['delta'][CON,:26]
                a=(d[:,::2]-d[:,1::2])/(2*RAD[CON,None,None])
                c=(d[:,::2]+d[:,1::2])/RAD[CON,None,None]**2
                ac=np.concatenate((a,c),axis=0).reshape(78,-1).T/SCALE.numpy()
                w=p['weights'][ROW]
                ix=np.sort(rng.choice(len(z),128,replace=False))
                grp=5*p['pre_visibility'][0]+np.digitize(p['range_m'],[5,15,30,60])
                out=standardize(z[ix],preproc()).numpy().astype(float)
                raw=np.column_stack((w[ix],np.sqrt((ac[ix]**2).mean(1)),ac[ix]))
                random=rng.permutation(len(ix))
                group=np.arange(len(ix))
                for g in np.unique(grp[ix]):
                    j=np.flatnonzero(grp[ix]==g);group[j]=rng.permutation(j)
                fields.append((out,out[random],out[group],raw))
    return fields


def identification(train,val):
    def distinct(rows):
        r={}
        for x in rows:r.setdefault(x['scene'],x)
        return list(r.values())[:4]
    ts=descriptor_samples(distinct(train));vs=descriptor_samples(distinct(val))
    y=np.concatenate([r[3] for r in ts]);v=np.concatenate([r[3] for r in vs])
    high=v[:,1]>=np.quantile(y[:,1],.9)
    m=y.mean(0);threshold=np.quantile(y[:,1],.75)
    out=[]
    def score(label,p):
        for group,mask in [('all',np.ones(len(v),bool)),('high_train_p90',high)]:
            target=v[mask];prediction=p[mask]
            residual=target-prediction
            cos=(prediction[:,2:]*target[:,2:]).sum(1)/(np.linalg.norm(prediction[:,2:],axis=1)*np.linalg.norm(target[:,2:],axis=1)).clip(1e-12)
            fore=prediction[:,1]>threshold;actual=target[:,1]>threshold
            out.append(dict(control=label,population=group,features=int(mask.sum()),
                weight_mae=float(abs(residual[:,0]).mean()),
                sensitivity_rmse=float(np.sqrt(np.mean(residual[:,1]**2))),
                detectable_vs_weak_accuracy=float((fore==actual).mean()),
                signed_a_rmse=float(np.sqrt(np.mean(residual[:,2:41]**2))),
                signed_c_rmse=float(np.sqrt(np.mean(residual[:,41:]**2))),
                coefficient_direction_cosine=float(cos.mean()),
                matched_aggregate_response_rmse=float(np.sqrt(np.mean(residual[:,2:].reshape(len(vs),128,-1).mean(1)**2))) if group=='all' else None))
    score('train_population_mean',np.repeat(m[None],len(v),axis=0))
    for i,n in enumerate(('genuine','frame_permutation','visibility_range_permutation')):
        x=np.concatenate([r[i] for r in ts]); test=np.concatenate([r[i] for r in vs])
        x=np.c_[np.ones(len(x)),x];test=np.c_[np.ones(len(test)),test]
        reg=np.eye(x.shape[1])*10;reg[0,0]=0
        pred=test@np.linalg.solve(x.T@x+reg,x.T@y)
        score(n,pred)
    return out


def main():
    setup(2)
    rows=load('association.json')['tracks']
    train=[r for r in rows if r['partition']=='train']
    val=[r for r in rows if r['partition']=='validation']
    diag=sorted(train,key=lambda r:(r['scene'],r['camera']))[0]
    out=dict(track={k:diag[k] for k in ('scene','camera','condition')},fit=fits(diag),
             identifiability=identification(train,val),
             identifiability_protocol='Four distinct Train and four distinct Validation scenes, one camera each, 4 frames and 128 features each. Ridge 10 fixed. Matched train and validation permutations. No Test use.')
    (HERE/'capacity-identifiability.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
