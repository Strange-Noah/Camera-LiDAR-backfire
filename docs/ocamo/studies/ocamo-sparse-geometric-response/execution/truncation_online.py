"""Raw/normalized/projected truncations through frozen SGR online optimizers."""
from dataclasses import replace
from time import monotonic, process_time, sleep

import numpy as np

from instrumented_arm import Arm
from observation_source import exact_original_loss
from online_ablation import ARMS, INITIAL_PERIOD, REFERENCE_SECONDS, ReplayClock
from phase_ii.line_b.realtime import DeadlineReached
from supplement_clock import causal_replay
from truncation import variants


def subset_frame(frame, ordered_ids, archived, mode):
    """The physical evaluator accepts the truncated mass without rebinding the subset."""
    selected=np.asarray(ordered_ids,dtype=int)
    if len(selected)==0 or len(set(selected))!=len(selected):
        raise ValueError('Expected a nonempty frozen subset of distinct feature indices')
    full=np.asarray(archived,dtype=np.float64)
    if full.shape!=(len(frame.points),):
        raise ValueError('Archived Oracle weights and current feature population differ')
    table=dict(variants(full[selected],len(full)))
    if mode not in table:
        return None
    w=table[mode]
    return replace(frame,points=frame.points[selected],norms=frame.norms[selected],
                   feature_ids=frame.feature_ids[selected],weights=w)


def original_replay(timestamps, load_current, policy, tracker_factory, check):
    """Use the original tracker/burn-in and one stencil on the fixed subset."""
    tracker=tracker_factory()
    trace=[]
    previous_finish=0.
    for i,timestamp in enumerate(timestamps):
        check()
        start,cpu=monotonic(),process_time()
        before=np.asarray(tracker.theta).copy()
        frame,details=policy(load_current(i),before,i)
        calls=0
        newest=None
        state='ZERO_MASS'
        if frame is not None:
            def objective(theta):
                nonlocal calls
                calls+=1
                if calls>7: raise ValueError('Frozen stencil exceeded seven evaluations')
                return exact_original_loss(frame,theta)
            state=tracker.update(objective)
            newest=np.asarray(tracker.theta).tolist()
        wall=monotonic()-start
        arrival=float(timestamp-timestamps[0])
        available=max(previous_finish,arrival)
        previous_finish=available+wall
        trace.append({'observation':i+1,'theta_before':before.tolist(),'theta':newest,
                      'optimizer_status':str(state),'calls':calls,'cpu_s':process_time()-cpu,
                      'wall_s':wall,'arrival_s':arrival,'finish_s':previous_finish,
                      'privileged_oracle':True,**details})
    return trace


def bounded_replay(timestamps,load_current,policy,*,optimizer,resource,timing,check):
    """Apply the original slot clock; no GT access within solver calls."""
    if optimizer not in ('S','Q','T') or resource not in (None,.02,.05):
        raise ValueError('Outside the frozen optimizer or resource set')
    if timing not in ('optimizer_only','kernel_ready_end_to_end','archive_to_output_end_to_end'):
        raise ValueError('Unknown frozen clock')
    clock=ReplayClock('optimizer_only' if timing=='optimizer_only' else 'end_to_end')
    source=tuple(load_current(i) for i in range(len(timestamps))).__getitem__ if timing=='kernel_ready_end_to_end' else load_current
    active=np.zeros(3)
    arm=Arm(ARMS[optimizer])
    audit={}
    def load(i):
        check()
        return clock.prepare(source,i)
    def step(prefix,meter,publish):
        nonlocal active
        check()
        i=len(prefix)-1
        initial=active.copy()
        started,cpu=monotonic(),process_time()
        row={'theta_before':initial.tolist(),'privileged_oracle':True}
        audit[i]=row
        try:
            model,details=meter.operation(clock.prepare,policy,prefix[-1],initial,i)
            row.update(details)
            meter.guard()
            if model is None:
                row['status']='ZERO_MASS'
                return
            calls=0
            def value(frame,theta):
                nonlocal calls
                calls+=1
                return exact_original_loss(frame,theta)
            def output(candidate):
                nonlocal active
                if not publish(candidate): return False
                active=np.asarray(candidate,dtype=float).copy()
                return True
            try:
                arm.step((model,)*(i+1),meter,output,value)
            finally:
                row['loss_calls']=calls
        except DeadlineReached:
            row['policy_or_optimizer_timeout']=True
            raise
        finally:
            row.update(cpu_s=process_time()-cpu,wall_s=monotonic()-started,
                       excluded_preparation_wall_s=clock.excluded_seconds)
    budget={'reference_seconds':REFERENCE_SECONDS} if resource is None else {'alpha':resource,'initial_period':INITIAL_PERIOD}
    trace=causal_replay(timestamps,load,step,strict=True,clock=clock,wait=sleep,**budget)
    for result in trace:
        i=result['observation']
        result.update(audit.get(i-1,{}))
        result.update(arm.trace.get(i,{}))
    return trace
