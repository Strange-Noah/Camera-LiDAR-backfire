import pytest
import torch
from phase_iii.networks import DeepSets, ResponsePredictor, SetTransformer, train_track, weights


torch.set_num_threads(1)


@pytest.mark.parametrize("temperature", [0., .2, 1.])
def test_projection_and_aligned_gradients(temperature):
    x = torch.tensor([-.12,.19,4.,4.2,3.9,4.25],dtype=torch.float64,requires_grad=True)
    mask = torch.tensor([True,True,False,False,False,False])
    out = weights(x,mask,.5,temperature)
    assert abs(float(out.sum().detach())-len(x)) < 1e-10
    assert abs(float(out[mask].sum().detach())-3.) < 1e-10
    assert bool(torch.all((out>=0)&(out<=4)))
    assert torch.autograd.gradcheck(lambda y: weights(y,mask,.5,temperature), (x,))
    perm = torch.tensor([3,4,1,2,5,0])
    torch.testing.assert_close(weights(x[perm],mask[perm],.5,temperature),out[perm])
    big = weights(x.detach()*100_000,mask,.5,temperature)
    assert abs(float(big.sum())-len(x)) < 1e-7


@pytest.mark.parametrize("label", ["N0","N1-medium","N1-large","N2","N3"])
def test_whole_frame_permutation(label):
    torch.manual_seed(20261127)
    x = torch.randn(12,7)
    perm = torch.randperm(len(x))
    model = SetTransformer(7) if label == "N2" else ResponsePredictor(7) if label == "N3" else DeepSets(7,label)
    torch.testing.assert_close(model(x[perm]),model(x)[perm],atol=2e-6,rtol=2e-5)


def test_track_gradient_same_as_joint_objective():
    import copy
    torch.manual_seed(20261127)
    model=DeepSets(5,"N0").double()
    reference=copy.deepcopy(model)
    frames=[{"observed":torch.randn(12,5,dtype=torch.float64),
             "observable_mask":torch.zeros(12,dtype=torch.bool),
             "p":torch.randn(4,12,dtype=torch.float64)/12,
             "teacher_q":torch.randn(4,dtype=torch.float64)} for _ in range(40)]
    opt=lambda net:torch.optim.AdamW(net.parameters(), lr=.001)
    train_track(model,frames,opt(model),"R")
    values=[((f["p"] @ weights(reference(f["observed"])) - f["teacher_q"])**2).mean() for f in frames]
    torch.stack(values).mean().backward()
    opt(reference).step()
    for p,q in zip(model.parameters(),reference.parameters(),strict=True):
        torch.testing.assert_close(p,q)
