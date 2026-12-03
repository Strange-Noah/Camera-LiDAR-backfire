"""Budget signals cross exactly their intended boundaries."""
import json,sys
from pathlib import Path
from phase_ii.common import WorkLimitExceeded,atomic_json
from phase_ii.line_b.realtime import DeadlineReached
from supplement_clock import causal_replay
class Clock:
    time=0.
    def now(self):return self.time
    def sleep(self,t):self.time+=t

def run(step):
    clock=Clock()
    return causal_replay([0.,1.],lambda i:i,step(clock),alpha=.01,initial_period=1.,
                         strict=True,clock=clock.now,wait=clock.sleep)
def wall(clock):
    def step(_,meter,publish):
        clock.time+=.02
        meter.guard()
    return step
def feu(clock):
    def step(_,meter,publish):
        for i in range(7):meter.operation(lambda:None)
        raise DeadlineReached('loss-only FEU limit')
    return step
def other(error):
    def factory(_):
        def step(*args):raise error
        return step
    return factory
assert all(row['budget_expired'] for row in run(wall))
assert all(row['budget_expired'] and row['operations']==8 for row in run(feu))
for error in (ValueError('optimizer failure'),WorkLimitExceeded('lease cutoff')):
    try:run(other(error))
    except type(error) as hit:assert hit is error
    else:raise AssertionError('non-frame error swallowed')
atomic_json(Path(sys.argv[1]),dict(wall_slot='accepted',seven_loss_budget='accepted',
    optimizer_error_propagates=True,lease_cutoff_propagates=True))
