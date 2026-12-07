"""Explicit small-run or resumable candidate orchestration for A0–A5."""
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import time

import numpy as np
from scipy.linalg import lstsq
import torch

from .data import LazyTrack, materialize
from .descriptors import History, physical_descriptors, conservative_certificate
from .evaluation import evaluate
from .responses import project, tensor_objective, windows
from .training import MODULES, SEEDS, key, train
from .weight_space import constrained_response, max_margin, projected_descent, starts


def _weights_at_window(track, begin, end):
    response = track.response
    rows, q, z = response.matrices(begin, end)
    return response.counts[begin:end], q, z, track.teacher[rows]


def run_weight_audit(track, frozen, options, bank_evaluator=None):
    if track.partition != "train" or track.m2_g is None:
        raise ValueError("A0 uses only pilot train tracks and the original M2-G weights")
    schedule = windows("Tmix")
    rows, started = {}, time.perf_counter()
    response = track.response

    def value_gradient(candidate):
        x = torch.tensor(candidate, requires_grad=True)
        val, _ = tensor_objective("G0", x, torch.as_tensor(track.teacher), response, schedule, frozen_g0=frozen)
        gradient, = torch.autograd.grad(val, x)
        return float(val.detach()), gradient.numpy()

    fitted = {}
    for name, weights in starts(track.teacher,track.m2_g,response.counts,SEEDS[0]).items():
        w, history, reason = projected_descent(value_gradient,weights,response.counts,
                                               options["residual_tolerance"], options.get("max_steps",200))
        fitted[name] = w
        rows[name] = dict(trajectory=history, termination=reason,
                          construction=evaluate(response,track.teacher,w,options["signed_tolerance"]),
                          held_out=None if track.held_out is None else evaluate(track.held_out,track.teacher,w,options["signed_tolerance"]))
    if bank_evaluator is not None:
        for name, result in bank_evaluator(track, fitted).items():
            rows[name]["bank_best"] = result
    frontier = []
    for begin, end, _ in schedule:
        counts,q,z,y = _weights_at_window(track,begin,end)
        w, receipt = max_margin(z,counts,options["lp_timeout_seconds"])
        result = dict(window=[begin,end], lp=receipt, oracle_gamma=float(min(z@y)))
        if w is not None and receipt["status"] == "ACCEPTED":
            result["frontier"] = {}
            if track.held_out is not None:
                _, qh, zh = track.held_out.matrices(begin,end)
                result["M_held_out"] = dict(gamma=float(min(zh@w)), response_error=float(np.mean((qh@(w-y))**2)))
            for alpha in (0,.5,1.):
                gamma = result["oracle_gamma"]+alpha*(receipt["gamma"]-result["oracle_gamma"])
                wc, report = constrained_response(q,z,y,counts,gamma,(1-alpha)*y+alpha*w,options["qp_iterations"])
                if track.held_out is not None:
                    report.update(held_out_gamma=float(min(zh@wc)), held_out_response_error=float(np.mean((qh@(wc-y))**2)))
                result["frontier"][str(alpha)] = dict(target_gamma=gamma,**report)
        frontier.append(result)
    return dict(track=key(track), G0=rows, frontier=frontier, seconds=time.perf_counter()-started)


def train_module_scales(tracks):
    accum = {k: [] for k in MODULES}
    if not tracks or any(t.partition!="train" for t in tracks):
        raise ValueError("new descriptor scaling requires Train")
    for specification in tracks:
        t = materialize(specification)
        for module in MODULES:
            values = t.modules[module]
            seen = np.isfinite(values)
            obs = np.where(seen,values,0.)
            accum[module].append((seen.sum(0),obs.sum(0),np.square(obs).sum(0)))
    result = {}
    for module, events in accum.items():
        n, total, squares = np.array(events).sum(0)
        n = np.maximum(n,1)
        mean = total/n
        std = np.sqrt(np.maximum(squares/n - mean**2,0.))
        result[module] = (mean,np.where(std < 1e-6,1.,std))
    return result


def _ridge(train_matrix, train_labels, test_matrix, alpha=1.):
    x = np.column_stack((np.ones(len(train_matrix)),train_matrix))
    q = np.column_stack((np.ones(len(test_matrix)),test_matrix))
    penalty = np.eye(x.shape[1])*np.sqrt(alpha)
    penalty[0,0] = 0.
    solution = lstsq(np.vstack((x,penalty)),np.vstack((train_labels,np.zeros((len(penalty),train_labels.shape[1])))))[0]
    return q@solution


def descriptor_audit(train_track, val_track, scales, limit=3000):
    from .training import features

    if train_track.partition != "train" or val_track.partition != "validation":
        raise ValueError("descriptor audit may not select models with Test")
    rng = np.random.default_rng(SEEDS[0])
    selected = [np.sort(rng.choice(len(t.teacher),min(limit,len(t.teacher)),replace=False))
                for t in (train_track,val_track)]
    def response(track, idx):
        return np.column_stack((track.response.odd[idx]/track.response.scale_a,track.response.even[idx]/track.response.scale_c))
    labels = [response(t,idx) for t,idx in zip((train_track,val_track),selected)]
    reports={}
    for variant in ("X0","Xnew","Xnew-shuffled"):
        inputs = [features(t,"X0" if variant=="X0" else "Xnew",scales).numpy()[i]
                  for t,i in zip((train_track,val_track),selected)]
        if variant.endswith("shuffled"):
            start = train_track.x0.shape[1]*2
            for x in inputs:
                x[:,start:] = x[rng.permutation(len(x)),start:]
        fitted = _ridge(inputs[0],labels[0],inputs[1])
        target = labels[1]
        half = target.shape[1]//2
        norms = np.linalg.norm(target,axis=1)
        pred_norm = np.linalg.norm(fitted,axis=1)
        denominator = norms*pred_norm
        cosine = np.divide((fitted*target).sum(1), denominator, out=np.zeros(len(target)), where=denominator>0)
        threshold = float(np.quantile(np.linalg.norm(labels[0], axis=1),.9))
        detectable = float(np.quantile(np.linalg.norm(labels[0], axis=1),.25))
        reports[variant] = dict(detectable_accuracy=float(np.mean((norms>detectable)==(pred_norm>detectable))),
                                odd_mse=float(np.mean((fitted[:,:half]-target[:,:half])**2)),
                                even_mse=float(np.mean((fitted[:,half:]-target[:,half:])**2)),
                                response_cosine=float(cosine.mean()),
                                sensitivity_accuracy=float(np.mean((norms>threshold)==(pred_norm>threshold))))
    return reports


def history_track(track, observable_history, mode):
    """Append the previous observable state; no privileged arrays are consumed."""
    states = observable_history[track.scene,track.camera]
    if len(states) != 40:
        raise ValueError("history must have 40 observed completions")
    history = History(mode,len(states[0][1]))
    added=[]
    for index,(anchor,state) in enumerate(states):
        prior=history.prior(track.scene,index,anchor)
        added.append(np.tile(prior,(track.response.counts[index],1)))
        history.complete(track.scene,index,anchor,state)
    modules = dict(track.modules)
    modules["XV"] = np.column_stack((track.modules["XV"],np.concatenate(added)))
    return replace(track, modules=modules)


def run(stage, context, options):
    frozen = context.get("frozen_model")
    if stage == "A0":
        return [run_weight_audit(materialize(track),frozen,options,context.get("bank_evaluator")) for track in context["pilot_tracks"]]
    if stage == "A1":
        return synthetic()
    if stage == "A2":
        if "observed" in context:
            return physical_descriptors(context["observed"], conservative_certificate)
        return descriptor_audit(materialize(context["train_tracks"][0]), materialize(context["validation_tracks"][0]),
                                context["scales"], options.get("diagnostic_rows",3000))
    if stage not in ("A3","A4","A5"):
        raise ValueError(f"unknown Line A stage {stage}")
    loss = options["loss"]
    descriptor = options["descriptor"]
    schedule = options.get("schedule","Tmix")
    order = context["train_tracks"]
    validation = context["validation_tracks"]
    scales = context["scales"]
    if stage == "A3" and schedule != "Tmix":
        raise ValueError("A3 uses Tmix")
    if stage == "A5":
        if not context.get("accepted_a4_history_gate",False):
            return dict(status="BLOCKED", reason="A4 Validation history gate not met")
        def with_history(spec):
            return LazyTrack(spec.scene,spec.camera,spec.condition,spec.partition,
                             lambda: history_track(materialize(spec),context["observable_history"],options["history"]))
        order = [with_history(t) for t in order]
        validation = [with_history(t) for t in validation]
        scales = dict(scales, **train_module_scales(order))
    return train(order,validation,frozen,scales,loss,descriptor,schedule,options,
                 context["checkpoint"],context["identity"],context.get("bank_evaluator"))


def synthetic():
    from .responses import Response

    n = np.array([2])
    a = np.array([[0.],[0.]])
    c = np.array([[1.],[3.]])
    response = Response(a,c,n,np.array([.1]),np.ones(1),np.ones(1))
    _,q,z = response.matrices(0,1)
    w, lp = max_margin(z,n,5)
    if lp["status"] != "ACCEPTED" or not np.allclose(w,[0,2]):
        raise RuntimeError(f"synthetic max-margin reference failed: {lp}")
    qp, receipt = constrained_response(q,z,np.ones(2),n,2.5,np.array([.4,1.6]),100)
    if receipt["status"] != "ACCEPTED" or not np.allclose(qp,[.5,1.5],atol=1e-5):
        raise RuntimeError(f"synthetic response frontier failed: {receipt}")
    wt = torch.tensor([.4,1.6],requires_grad=True,dtype=torch.float64)
    y = torch.as_tensor([1.,1.])
    value,_ = tensor_objective("R",wt,y,response,[(0,1,1.)])
    value.backward()
    reference = q.T@(q@(wt.detach().numpy()-1.))
    np.testing.assert_allclose(wt.grad, reference)
    return dict(status="SYNTHETIC-PASS", analytic_lp_solution=w.tolist(), lp=lp, qp=receipt,
                r_gradient=wt.grad.tolist())
