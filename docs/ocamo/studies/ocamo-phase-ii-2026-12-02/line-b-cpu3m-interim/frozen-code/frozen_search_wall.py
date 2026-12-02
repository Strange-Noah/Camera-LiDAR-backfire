"""Budget frozen search primitives in real time, retaining observation-independent geometry."""
import heapq
import json
import numpy as np
from phase_ii.line_b.derivatives import right_derivatives
from phase_ii.line_b.realtime import timed_minimize
from phase_ii.line_b.search import LIMIT, hierarchical_grid, trust_region

class WallObjective:
    def __init__(self,evaluator,frame,meter):
        self.evaluator=evaluator
        self.frame=frame
        self.meter=meter
        self.nbound=0
        self.nderivative=0

    def bound(self,lo,hi):
        center=(lo+hi)/2
        radius=float(np.nextafter(np.linalg.norm((hi-lo)/2),np.inf))
        val=self.meter.operation(self.evaluator.region_bound,self.frame,center,radius)
        self.nbound+=1
        return val

    def right_model(self,theta,prefix,scope):
        result=self.meter.operation(right_derivatives,self.evaluator,self.frame,theta)
        self.nderivative+=1
        return result.gradient,result.hessian

def new_tree():
    return [[[-LIMIT]*3,[LIMIT]*3]]

def restore_tree(serialized):
    boxes=json.loads(serialized)
    if not boxes:
        raise ValueError('empty region geometry')
    volume=0.
    for lo,hi in boxes:
        lo,hi=np.asarray(lo),np.asarray(hi)
        if lo.shape!=(3,) or hi.shape!=(3,) or not np.all(lo<hi) or np.any(lo<-LIMIT) or np.any(hi>LIMIT):
            raise ValueError('invalid region geometry')
        volume+=np.prod(hi-lo)
    if not np.isclose(volume,(2*LIMIT)**3,rtol=1e-10):
        raise ValueError('region geometry volume changed on recovery')
    return boxes

def bounded(obj, score, incumbent, state):
    """Invalidate previous-observation bounds and commit only fully bounded splits."""
    heap=[]
    for i,(lo,hi) in enumerate(state):
        heapq.heappush(heap,(obj.bound(np.array(lo),np.array(hi)),i))
    while heap:
        lower,index=heap[0]
        if lower>incumbent()+1e-10 or incumbent()-lower<=1e-10:
            return
        lo,hi=map(np.array,state[index])
        middle=(lo+hi)/2
        if np.max(hi-lo)<1e-9:
            return
        score(middle)
        axis=int(np.argmax(hi-lo))
        left_hi,right_lo=hi.copy(),lo.copy()
        left_hi[axis]=right_lo[axis]=middle[axis]
        dl=obj.bound(lo,left_hi)
        dr=obj.bound(right_lo,hi)
        heapq.heappop(heap)
        state[index]=[lo.tolist(),left_hi.tolist()]
        heapq.heappush(heap,(dl,index))
        heapq.heappush(heap,(dr,len(state)))
        state.append([right_lo.tolist(),hi.tolist()])

def run_search(method, initial, score, best, meter, publish, obj, tree, explored, estimate):
    if method in ('DIRECT','BOBYQA'):
        return timed_minimize(method,score,initial,[(-LIMIT,LIMIT)]*3,meter,publish,
                              evaluation_estimate=estimate)
    if method=='Grid':
        hierarchical_grid(score,initial,retained=3,explored=explored)
    elif method=='RegionBounded':
        score(initial)
        bounded(obj,score,best,tree)
    elif method=='AnalyticalTrust':
        trust_region(obj,score,initial,1,'current',[])
    else:
        raise ValueError('unknown frozen solver')
    return None
