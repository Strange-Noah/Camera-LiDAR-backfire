"""Original wall-clock replay with the authorized additional physical shares."""
from dataclasses import dataclass
from math import isfinite
from time import monotonic, process_time, sleep


from phase_ii.line_b.realtime import DeadlineReached


@dataclass
class WorkMeter:
    deadline: float
    clock: object = monotonic
    cpu_clock: object = process_time
    cpu_seconds: float = 0.
    wall_seconds: float = 0.
    overruns: int = 0
    operations: int = 0

    def guard(self, estimate=0.):
        if not isfinite(estimate) or estimate < 0:
            raise ValueError("invalid operation estimate")
        if self.clock() + estimate >= self.deadline:
            raise DeadlineReached("wall-clock deadline")

    def operation(self, function, *args, estimate=0.):
        self.guard(estimate)
        started,cpu=self.clock(),self.cpu_clock()
        try:
            return function(*args)
        finally:
            ended=self.clock()
            self.wall_seconds+=ended-started
            self.cpu_seconds+=self.cpu_clock()-cpu
            self.overruns+=ended>self.deadline
            self.operations+=1


def causal_replay(timestamps, load, step, *, alpha=None, reference_seconds=None,
                  initial_period=None, strict=False, clock=monotonic, wait=sleep):
    """Replay availability in wall time. The algorithm sees only a frozen prefix.
    
    step(prefix, meter, publish) may publish a valid candidate mid-step. It owns
    serialized optimizer state; late candidates are excluded in strict mode.
    """
    timestamps=tuple(float(t) for t in timestamps)
    if len(timestamps)<2 or not all(isfinite(t) for t in timestamps) or any(a>=b for a,b in zip(timestamps,timestamps[1:])):
        raise ValueError("expected strictly increasing paired observation timestamps")
    if (alpha is None)==(reference_seconds is None):
        raise ValueError("choose exactly one causal budget")
    if alpha is not None and (alpha not in (.01,.02,.05,.1,.25,.5,1.) or initial_period is None or not isfinite(initial_period) or initial_period<=0):
        raise ValueError("initial period must be predefined for the alpha budget")
    if reference_seconds is not None and (not isfinite(reference_seconds) or reference_seconds<=0):
        raise ValueError("Original-matched allowance must be predefined")
    origin=clock()
    available=[origin+(t-timestamps[0]) for t in timestamps]
    trace=[]
    prefix=[]
    latest=None
    for i,arrival in enumerate(available):
        while clock()<arrival:
            wait(max(0.,arrival-clock()))
        started=clock()
        period=initial_period if i==0 else timestamps[i]-timestamps[i-1]
        budget=reference_seconds if alpha is None else alpha*period
        next_arrival=available[i+1] if i+1<len(available) else None
        deadline=arrival+budget
        meter=WorkMeter(deadline,clock)
        launched=latest
        latest_finish=None
        timed_out=False
        def publish(candidate):
            nonlocal latest,latest_finish
            now=clock()
            if strict and (now > deadline or (next_arrival is not None and now>=next_arrival)):
                return False
            candidate=tuple(float(x) for x in candidate)
            if len(candidate)!=3 or not all(isfinite(x) for x in candidate):
                raise ValueError("invalid candidate")
            latest=(i+1,candidate)
            latest_finish=now
            return True
        try:
            # Load all arrived but previously unread observations. Never peek ahead.
            while len(prefix)<=i:
                prefix.append(meter.operation(load,len(prefix)))
            step(tuple(prefix),meter,publish)
        except DeadlineReached:
            timed_out=True
        ended=clock()
        trace.append(dict(observation=i+1,available_time=arrival-origin,start_time=started-origin,
            finish_time=ended-origin,output_time=None if latest_finish is None else latest_finish-origin,
            output_version=latest[0] if latest else None,candidate=latest[1] if latest else None,
            fresh_output=latest is not launched,
            output_latency=None if latest_finish is None else latest_finish-arrival,
            deadline_miss=next_arrival is not None and (latest_finish is None or latest_finish>=next_arrival),
            budget_expired=timed_out or ended>deadline,slot_allowance=budget,
            backlog=max(0,sum(a<=ended for a in available)-len(prefix)),
            worker_wall_seconds=meter.wall_seconds,worker_cpu_seconds=meter.cpu_seconds,
            scheduler_and_unmetered_wall=max(0.,ended-started-meter.wall_seconds),
            operation_overruns=meter.overruns,operations=meter.operations))
    return trace

