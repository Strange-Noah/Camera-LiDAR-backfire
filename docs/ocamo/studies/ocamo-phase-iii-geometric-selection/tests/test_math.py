import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from phase_iii.geometry import Bank, BOUND, response_matrix, right_probe, rotation_error, signed_metrics
from phase_iii.teacher import (Domain, binary_truth, bounded_exchange, boundary_contribution, discretization_error,
                                max_margin, mirror, response_teacher)


def test_odd_even_signed_and_unresolved():
    a, c = np.array([[2.], [-2.]]), np.array([[3.], [3.]])
    p, b = response_matrix(a,c,[.5],[2.],[3.])
    np.testing.assert_allclose(p @ np.ones(2), [0,1])
    z = b @ np.ones(2)
    np.testing.assert_allclose(z, [1,1])
    assert signed_metrics(z,np.array([.5]),np.array([3.]),.5)["unresolved"] == 1


@pytest.mark.parametrize("n", [12, 13, 16])
def test_certificates_and_discrete_truth(n):
    rng = np.random.default_rng(123+n)
    b = rng.normal(size=(7,n))/n
    domain = Domain.effective(np.arange(n)%2==0,.5)
    w, lp = max_margin(b,domain)
    assert lp["status"] == "ACCEPTED" and abs(lp["gap"]) < 1e-7
    assert domain.residual(w) < 1e-8
    near, report = mirror(b,domain,64,10.)
    assert domain.residual(near) <= 1e-8 and report["lower"] <= lp["upper"]+1e-9
    assert lp["lower"] <= report["upper"]+1e-9
    unfrozen = Domain(np.zeros(n,dtype=bool))
    unconstrained, _ = max_margin(b,unfrozen)
    d, best = binary_truth(b)
    assert best <= min(b @ unconstrained)+1e-9
    assert sum(d)==n and (d==4).sum()==n//4 and ((d>0)&(d<4)).sum()==bool(n%4)
    diagnostics = boundary_contribution(b, w, lp["lambda_"], 1e-6)
    exact = sum(np.array(diagnostics[key]) for key in ("cap_actual","zero_actual","interior_signed"))
    np.testing.assert_allclose(exact,b @ w,atol=1e-12)
    assert abs(discretization_error(b,w,d)["margin_loss"]) <= np.max(np.abs(b@(d-w)))+1e-12
    updated = bounded_exchange(b,d,unfrozen,lp["lambda_"])
    assert min(b @ updated) >= min(b @ d)-1e-12


def test_context_reversal_and_right_rotation():
    a,b,c = np.array([-10.,10.]),np.array([10.,10.]),np.array([-3.,8.])
    def signed(q): return np.array([q[1]+2*q[0],q[1]-2*q[0]])
    assert min(signed(a)) == min(signed(b)) == -10
    assert min(signed(a+b)) == 20
    assert min(signed(a+c)) < min(signed(b+c))
    x, y = np.array([.2,.1,0.]), np.array([0.,.1,-.2])
    native = right_probe(x,y)
    np.testing.assert_allclose(Rotation.from_rotvec(native).as_matrix(),
                               Rotation.from_rotvec(x).as_matrix() @ Rotation.from_rotvec(y).as_matrix())
    assert abs(rotation_error(x,native)-np.linalg.norm(y))<1e-12


def test_shared_bank_once_and_flatness():
    truth = np.array([.015,-.015,.025])
    calls = []
    def terms(theta):
        calls.append(theta.copy())
        return np.array([np.square(theta-truth).sum(),-np.square(theta-truth).sum()])
    w = np.array([[1,1],[0,1]])
    bank = Bank(w,terms)
    stages = bank.refine(np.zeros(3),truth)
    losses = np.asarray(bank.losses)
    assert len(calls) == len(bank.candidates) and len(stages)==5
    assert np.max(np.abs(bank.candidates)) <= BOUND
    np.testing.assert_allclose(losses[:,0],[terms(x)@w[:,0] for x in bank.candidates])
    first, flat = bank.metrics(truth,1e-7,0.,0)
    assert first["so3_deg"] < 1e-12 and flat["max_tie_error"] > 18


def test_feature_space_qp():
    domain = Domain.effective(np.array([True,False]), 1.)
    p = b = np.eye(2)
    w0 = np.array([2.,0.])
    w, cert = response_teacher(p,b,np.array([0.,2.]),domain,w0,cap=10)
    np.testing.assert_allclose(w, w0, atol=1e-7)
    assert cert["status"] == "ACCEPTED"
    free = Domain(np.zeros(2, dtype=bool))
    w, cert = response_teacher(p,b,np.array([2.,0.]),free,np.ones(2),gamma=.5,cap=20)
    np.testing.assert_allclose(w,[1.5,.5],atol=1e-7)
    assert cert["status"] == "ACCEPTED" and abs(cert["upper"]-.25)<1e-7
