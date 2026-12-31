"""Prediction-only and post-freeze commands. Requires an authorized cloud worker."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from replay import predict, evaluate, point_bank, accumulate

def digest(b):
    return hashlib.sha256(b).hexdigest()

def dump(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False,
                      default=lambda v:v.tolist()).encode()

def predict_arrays(a,seed):
    allowed={'selection','held','group','frame','selection_R','held_R'}
    assert set(a)==allowed
    make,test=np.asarray(a['selection_R']),np.asarray(a['held_R'])
    x,y=a['selection'],a['held']
    assert x.shape==(len(a['group']),len(make)) and y.shape==(len(a['group']),len(test))
    assert y.shape[1]>0 and np.isfinite(y).all() and (y>=0).all()
    assert make.shape[1:]==test.shape[1:]==(3,3)
    for R in (make,test):
        assert np.isfinite(R).all() and np.allclose(R.transpose(0,2,1)@R,np.eye(3),rtol=0,atol=1e-6)
        assert np.min(np.linalg.det(R))>.99999
    # The held candidates must have no exact construction-bank duplicates.
    from scipy.spatial import cKDTree
    assert cKDTree(make.reshape(-1,9)).query(test.reshape(-1,9))[0].min()>1.e-8
    return dict(bank=test,scores=point_bank(x,y,a['group'],a['frame'],seed))

def main():
    if not __debug__:raise RuntimeError('assertions required')
    ap=argparse.ArgumentParser()
    ap.add_argument('operation',choices=['votes','points','anchors','prefix','score-votes'])
    ap.add_argument('input',type=Path)
    ap.add_argument('sha256')
    ap.add_argument('output',type=Path)
    ap.add_argument('--truth',type=Path)
    args=ap.parse_args()
    assert (args.truth is not None)==(args.operation=='score-votes')
    data=args.input.read_bytes()
    assert digest(data)==args.sha256
    if args.operation=='votes':
        from private_worker import records
        # Invoked inside the V0.2 authorized reader. No annotation path.
        result=predict(records(data),args.sha256)
    elif args.operation=='score-votes':
        obj=json.loads(data)
        assert obj['operation']=='votes'
        label=json.loads(args.truth.read_bytes())
        assert label['trace_sha256']==obj['input']
        truth=np.asarray(label['Q'])
        assert truth.shape==(3,3) and np.allclose(truth@truth.T,np.eye(3)) and np.linalg.det(truth)>.99999
        result=evaluate(obj['data'],truth)
    else:
        import io
        with np.load(io.BytesIO(data),allow_pickle=False) as a:
            if args.operation=='points':
                result=predict_arrays(a,20261231)
            elif args.operation=='prefix':
                assert set(a)=={'rotation','scores'}
                result=accumulate(a['rotation'],a['scores'])
            elif args.operation=='anchors':
                from oracle import anchors
                assert set(a)=={'even','odd','held','slots'}
                assert a['even'].shape==a['odd'].shape
                assert np.all((a['slots']>=0)&(a['slots']<a['held'].shape[1]))
                result=anchors(list(zip(a['even'],a['odd'])),a['held'],a['slots'])
    payload=dump(dict(operation=args.operation,input=args.sha256,data=result))
    with args.output.open('xb') as f:f.write(payload)
    assert args.output.read_bytes()==payload
    print(args.operation,digest(payload))

if __name__=='__main__':main()
