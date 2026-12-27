"""Frozen PF checkpoint, batch size one. Run inside the verified PF checkout."""
import os, hashlib, random
from pathlib import Path
import numpy as np
import torch
import yaml
import yaml_include

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def load_frozen():
    from models.model import ProjDualFusion
    from models.tools.csrc import wrapper
    import chamfer, pointnet2_ops, knn_cuda
    for name in ('_correlation_forward_cuda','_furthest_point_sampling_cuda','_k_nearest_neighbor_cuda'):
        assert callable(getattr(wrapper,name)),name
    yaml.add_constructor("!inc",yaml_include.Constructor(base_dir='.'),yaml.SafeLoader)
    assert digest('original.yml')=='356a66249279d0235335c34b6318542b8a0183d04904fd4e81debac55743691d'
    cfg=yaml.safe_load(Path('original.yml').read_text())
    assert cfg['model']['type']=='ProjDualFusion'
    args=cfg['model']['args']
    args['encoder_argv']['img_encoder_args']['cache_dir']=str(Path(os.environ['TORCH_HOME'])/'hub')
    checkpoint=Path('pretrained/model_nusc_r10_t0.5.pth')
    assert digest(checkpoint)=='71b28d665da5c8d17f7c93850fd5096c70dce8aeff0830b1702fb6be8525a0c8'
    assert digest('pretrained/kitti_pointgpt_tiny.pth')=='f63b5b0f3ce6caa6aaa6a185b207b8f1880fe3832d85f9e0141a82508fdcc76c'
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)['model']
    if all(k.startswith('module.') for k in state):
        state={k[7:]:v for k,v in state.items()}
    net=ProjDualFusion(**args)
    net._lazy_init()
    net=net.cuda().eval().requires_grad_(False)
    net.load_state_dict(state,strict=True)
    actual=net.state_dict()
    assert set(actual)==set(state) and len(state)==426
    for k,t in actual.items():
        assert t.dtype==state[k].dtype and torch.equal(t.cpu(),state[k]),k
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    return net

class Backend:
    def __init__(self,net):
        self.net=net

    @torch.inference_mode()
    def run(self,image,xyz,K,x0,lock,seed):
        from models.util import se3
        torch.manual_seed(seed % (2**63))
        random.seed(seed)
        np.random.seed(seed % (2**32))
        rgb=torch.as_tensor(image[None],device='cuda',dtype=torch.float32)
        pts=torch.as_tensor(xyz[None],device='cuda',dtype=torch.float32)
        cam=dict(sensor_h=224,sensor_w=448,projection_mode='perspective')
        for name,v in zip(('fx','fy','cx','cy'),(K[0,0],K[1,1],K[0,2],K[1,2])):
            cam[name]=torch.tensor([float(v)],dtype=torch.float32,device='cuda')
        X=torch.as_tensor(x0[None],dtype=torch.float64,device='cuda')
        steps=[]
        with self.net.cache_manager(rgb,pts):
            for _ in range(3):
                w,u=self.net(rgb,pts,X.float(),cam)
                twist=torch.cat([w,u],dim=-1).double()
                applied=twist.clone()
                if lock:applied[:,3:]=0
                delta=se3.exp(applied)
                X=delta@X
                steps.append((twist[0].cpu().numpy(),delta[0].cpu().numpy(),X[0].cpu().numpy()))
                if not torch.isfinite(twist).all() or not torch.isfinite(X).all():break
        torch.cuda.synchronize()
        return steps
