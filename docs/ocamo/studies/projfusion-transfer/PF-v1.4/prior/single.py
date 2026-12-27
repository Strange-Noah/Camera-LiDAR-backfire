"""One-row PF kernels with frame-local reuse. No grouping by approximate pose.
Optional CUDA graphs only capture pure fixed-shape feature and prediction calls.
"""
import numpy as np,torch
from pf_backend import Backend
from fast import mapping
from collections import Counter
class Graph:
    def __init__(self,fn):
        self.fn=fn
        self.graph=None
        self.disabled=False
    def __call__(self,*args):
        if self.disabled:return self.fn(*args)
        if self.graph is None:
            self.buf=[x.clone() for x in args]
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):out=self.fn(*self.buf)
            torch.cuda.current_stream().wait_stream(stream)
            try:
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):
                    self.out=self.fn(*self.buf)
                self.graph=g
            except RuntimeError:
                self.disabled=True
                return self.fn(*args)
        for x,y in zip(self.buf,args):
            assert x.shape==y.shape and x.dtype==y.dtype
            x.copy_(y)
        self.graph.replay()
        return tuple(z.clone() for z in self.out)

class Single(Backend):
    def __init__(self,net,graph=True):
        super().__init__(net)
        self.counts=Counter()
        self.graph=graph
        enc=net.encoder
        def image(a):
            return (enc.fnet_2d(a).flatten(2).transpose(1,2),)
        def cloud(x):
            return enc.fnet_3d.extraction(x/enc.fnet_3d_max_depth)
        def fusion(f,xyz,p,X,K):
            info=dict(sensor_h=224,sensor_w=448,projection_mode='perspective',
                      fx=K[:,0,0],fy=K[:,1,1],cx=K[:,0,2],cy=K[:,1,2])
            try:
                enc.store_buffer_direct(dict(feat_2d=f,feat_3d=p,xyz=xyz))
                w,u=self.net(None,None,X,info)
                return (torch.cat([w,u],dim=1).double(),)
            finally:enc.clear_buffer()
        self.image,self.cloud,self.fusion=[Graph(fn) if graph else fn for fn in (image,cloud,fusion)]
    def modes(self):
        return [bool(getattr(f,'graph',None)) for f in (self.image,self.cloud,self.fusion)]
    @torch.inference_mode()
    def run_many(self,items):
        from models.util import se3
        assert not self.net.training
        rng=torch.cuda.get_rng_state()
        images,im=mapping(id(it[0]) for it in items)
        points,pc=mapping((id(it[0]),it[1].tobytes()) for it in items)
        def get(rows,j,dtype=torch.float32):
            return torch.as_tensor(np.stack([items[k][j] for k in rows]),device='cuda',dtype=dtype)
        imgs=[self.image(x)[0] for x in get(images,0).split(1)]
        pts=[self.cloud(x) for x in get(points,1).split(1)]
        keys=[(im[j],pc[j],x[2].tobytes(),x[3].tobytes()) for j,x in enumerate(items)]
        raw_ids,idx=mapping(keys)
        active,back=mapping((k,items[j][4]) for j,k in enumerate(keys))
        self.counts.update(dict(images=len(images),clouds=len(points),rows=len(items),fusion=len(raw_ids)+len(active)*2))
        K=get(range(len(items)),2)
        X=get(active,3,torch.float64)
        locked=torch.as_tensor([items[j][4] for j in active],device='cuda')
        ks=K.split(1)
        stages=[]
        for t in range(3):
            order=raw_ids if t==0 else active
            state=X.float().split(1)
            raw=torch.cat([self.fusion(imgs[im[j]],*pts[pc[j]],state[back[j]],ks[j])[0] for j in order])
            if t==0:raw=raw[[idx[j] for j in active]]
            twist=raw.clone()
            twist[:,3:]=torch.where(locked[:,None],0.,twist[:,3:])
            delta=se3.exp(twist)
            X=delta@X
            stages.append(torch.cat((raw,delta.flatten(1),X.flatten(1)),1))
        values=torch.stack(stages,1)[back].cpu().numpy()
        if not torch.equal(rng,torch.cuda.get_rng_state()):raise ArithmeticError('random inference')
        if not np.isfinite(values).all():raise ArithmeticError('non-finite')
        return [[(v[:6],v[6:22].reshape(4,4),v[22:].reshape(4,4)) for v in row] for row in values]

