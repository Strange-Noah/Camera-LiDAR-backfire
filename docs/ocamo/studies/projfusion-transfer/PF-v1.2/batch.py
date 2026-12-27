"""Batched GPU path for independent states. One input per trajectory per call."""
import numpy as np
import torch
from pf_backend import Backend

class Batched(Backend):
    @torch.inference_mode()
    def run_many(self,items):
        from models.util import se3
        if not items:return []
        if len(items)==1:return [self.run(*items[0])]
        # The frozen eval graph must be RNG-free. Verify before enabling batches.
        dev='cuda'
        def pack(i,dtype):
            a=np.stack([x[i] for x in items])
            return torch.from_numpy(a).to(device=dev,dtype=dtype)
        rgb=pack(0,torch.float32)
        points=pack(1,torch.float32)
        k=pack(2,torch.float32)
        X=pack(3,torch.float64)
        lock=torch.tensor([x[4] for x in items],device=dev,dtype=torch.bool)
        info=dict(sensor_h=224,sensor_w=448,projection_mode='perspective',
                  fx=k[:,0,0],fy=k[:,1,1],cx=k[:,0,2],cy=k[:,1,2])
        rng=torch.cuda.get_rng_state()
        stages=[]
        with self.net.cache_manager(rgb,points):
            for _ in range(3):
                w,u=self.net(rgb,points,X.float(),info)
                twist=torch.cat([w,u],dim=-1).double()
                applied=twist.clone()
                applied[:,3:]=torch.where(lock[:,None],0.,twist[:,3:])
                delta=se3.exp(applied)
                X=delta@X
                stages.append(torch.cat((twist,delta.flatten(1),X.flatten(1)),dim=1))
        if not torch.equal(rng,torch.cuda.get_rng_state()):
            raise ArithmeticError('stochastic model requires paired singletons')
        # A failed step invalidates only its own row. Re-evaluate scalar path to localize it.
        outputs=torch.stack(stages,1).cpu().numpy()
        return [[(u[:6],u[6:22].reshape(4,4),u[22:].reshape(4,4)) for u in row]
                if np.isfinite(row).all() else self.run(*item)
                for row,item in zip(outputs,items)]
