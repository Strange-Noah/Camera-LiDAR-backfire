"""Frozen eval path. Cache lives for a single logical time slice, never across updates."""
from collections import Counter
import numpy as np
import torch
from batch import Batched

def mapping(keys):
    ids={};rows=[];back=[]
    for j,k in enumerate(keys):
        if k not in ids:ids[k]=len(rows);rows.append(j)
        back.append(ids[k])
    return rows,back

class Shared(Batched):
    def __init__(self,net,limit=96):
        super().__init__(net)
        self.limit=limit
        self.counts=Counter()

    @torch.inference_mode()
    def run_many(self,items):
        from models.util import se3
        if not items:return []
        assert not self.net.training
        enc=self.net.encoder
        rng=torch.cuda.get_rng_state()
        n=len(items)
        def chunks(ids):
            for start in range(0,len(ids),self.limit):yield ids[start:start+self.limit]
        def gpu(a,dtype=torch.float32):
            return torch.as_tensor(a,device='cuda',dtype=dtype)
        def gather(rows,col,dtype=torch.float32):
            return gpu(np.stack([items[i][col] for i in rows]),dtype)
        # Image references are immutable within advance(). Exact point bytes include order.
        images,im=mapping(id(it[0]) for it in items)
        points,pc=mapping((id(it[0]),it[1].tobytes()) for it in items)
        base=[(im[j],pc[j],x[2].tobytes(),x[3].tobytes()) for j,x in enumerate(items)]
        raw_ids,raw_inv=mapping(base)
        active,inv=mapping((key,items[j][4]) for j,key in enumerate(base))
        self.counts.update(dict(rows=n,images=len(images),clouds=len(points),fusion=len(raw_ids)+2*len(active)))
        rgb=torch.cat([enc.fnet_2d(gather(c,0)).flatten(2).transpose(1,2) for c in chunks(images)])
        clouds=[enc.fnet_3d.extraction(gather(c,1)/enc.fnet_3d_max_depth) for c in chunks(points)]
        xyz,feat=[torch.cat(t) for t in zip(*clouds)]
        del clouds
        K=gather(range(n),2)
        X=gather(active,3,torch.float64)
        locked=gpu([items[j][4] for j in active],torch.bool)
        def fuse(indices,state):
            pred=[]
            for c in chunks(indices):
                i=gpu([im[j] for j in c],torch.long)
                p=gpu([pc[j] for j in c],torch.long)
                k=K[c]
                info=dict(sensor_h=224,sensor_w=448,projection_mode='perspective',
                          fx=k[:,0,0],fy=k[:,1,1],cx=k[:,0,2],cy=k[:,1,2])
                # The upstream cache path does not read the two raw inputs.
                try:
                    enc.store_buffer_direct(dict(feat_2d=rgb[i],feat_3d=feat[p],xyz=xyz[p]))
                    w,u=self.net(None,None,state[len(pred)*self.limit:len(pred)*self.limit+len(c)].float(),info)
                    pred.append(torch.cat([w,u],dim=-1).double())
                finally:enc.clear_buffer()
            return torch.cat(pred)
        stages=[]
        for t in range(3):
            if t==0 and len(raw_ids)<len(active):
                raw=fuse(raw_ids,X[[inv[j] for j in raw_ids]])[[raw_inv[j] for j in active]]
            else:raw=fuse(active,X)
            applied=raw.clone()
            applied[:,3:]=torch.where(locked[:,None],0.,applied[:,3:])
            delta=se3.exp(applied)
            X=delta@X
            stages.append(torch.cat((raw,delta.flatten(1),X.flatten(1)),1))
        values=torch.stack(stages,1)[inv].cpu().numpy()
        if not torch.equal(rng,torch.cuda.get_rng_state()):raise ArithmeticError('random inference')
        return [[(v[:6],v[6:22].reshape(4,4),v[22:].reshape(4,4)) for v in row]
                if np.isfinite(row).all() else self.run(*it) for row,it in zip(values,items)]

