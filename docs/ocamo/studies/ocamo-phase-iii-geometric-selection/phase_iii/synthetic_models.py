"""Matched finite-update synthetic training. No sensor data is loaded."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from .geometry import signed_matrix
from .networks import DeepSets, ResponsePredictor, SetTransformer, weights, response_loss
from .synthetic import suite
from .teacher import Domain, max_margin, mirror


def datasets():
    noise = np.random.default_rng(20261128)
    result = []
    for split,index,mechanism,p,b,_ in suite():
        n,j = p.shape[1],p.shape[0]//2
        q = np.zeros((n,78),dtype=np.float32)
        q[:,:j], q[:,39:39+j] = (p[:j].T*n).astype(np.float32),(p[j:].T*n).astype(np.float32)
        observed = q + noise.normal(0,.3,q.shape).astype(np.float32)
        domain = Domain(np.zeros(n,dtype=bool))
        teacher, cert = max_margin(b,domain)
        if cert["status"] != "ACCEPTED":
            raise ArithmeticError("unaccepted synthetic ground truth")
        result.append((split,index,mechanism,j,torch.from_numpy(observed),torch.from_numpy(q),
                       torch.from_numpy(p),b,torch.from_numpy(p @ teacher),cert["lower"]))
    return result


def trial(destination, epochs=8):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cases = datasets()
    train = [case for case in cases if case[0]=="train"]
    validation = [case for case in cases if case[0]=="validation"]
    models = ("N0","N1-medium","N1-large","N2","N3")
    summary={}
    with destination.open("wb") as file, gzip.GzipFile(fileobj=file,mode="wb",mtime=0) as out:
        for label in models:
            torch.manual_seed(20261127)
            model = (ResponsePredictor(78) if label=="N3" else
                     SetTransformer(78) if label=="N2" else DeepSets(78,label))
            optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            history = []
            for epoch in range(epochs):
                order = np.random.default_rng(20261127+epoch).permutation(len(train))
                losses = []
                for i in order:
                    _,_,_,_,x,q,p,_,target,_ = train[i]
                    prediction = model(x)
                    loss = response_loss(prediction,q) if label=="N3" else (p @ weights(prediction)-target).square().mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if not torch.isfinite(loss) or any(not torch.isfinite(r.grad).all() for r in model.parameters()):
                        raise FloatingPointError(label)
                    optimizer.step()
                    losses.append(float(loss.detach()))
                with torch.no_grad():
                    vals=[]
                    for _,_,_,_,x,q,p,_,target,_ in validation:
                        pred=model(x)
                        vals.append(float(response_loss(pred,q) if label=="N3" else (p @ weights(pred)-target).square().mean()))
                history.append(dict(epoch=epoch+1,train=float(np.mean(losses)),validation=float(np.mean(vals))))
            gaps={}
            with torch.no_grad():
                for split,i,mechanism,j,x,q,p,b,target,truth in cases:
                    if split=="train":
                        continue
                    pred=model(x)
                    if label=="N3":
                        value=pred.numpy()
                        b_hat=signed_matrix(np.column_stack((value[:,:j],value[:,39:39+j])),
                                            np.ones(j),np.ones(j),np.ones(j))
                        domain=Domain(np.zeros(b.shape[1],dtype=bool))
                        candidate,exact=max_margin(b_hat,domain)
                        approx, ticket=mirror(b_hat,domain,16,1.)
                        if exact["status"]!="ACCEPTED":
                            raise ArithmeticError("predicted LP did not certify")
                        aux=dict(predicted_lp_exact=exact["lower"],predicted_lp_gap=exact["gap"],
                                 predicted_mirror=ticket,mirror_real_margin=float(min(b @ approx)))
                    else:
                        candidate=weights(pred).numpy()
                        aux={}
                    margin=float(min(b @ candidate))
                    gap=truth-margin
                    gaps.setdefault(split,[]).append(gap)
                    row=dict(model=label,split=split,index=i,mechanism=mechanism,margin=margin,
                             exact_lp_ground_truth=truth,real_gap=gap,**aux)
                    out.write((json.dumps(row,separators=(",",":"),allow_nan=False)+"\n").encode())
            summary[label]=dict(parameters=sum(p.numel() for p in model.parameters()),updates=len(train)*epochs,
                history=history,real_lp_gap={k:dict(cases=len(v),mean=float(np.mean(v)),p95=float(np.quantile(v,.95)))
                                            for k,v in gaps.items()})
    return summary


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    print(json.dumps(trial(args.destination),indent=2))
