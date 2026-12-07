"""Matched B2 physical policies. The replay owns arrival and publication."""
from copy import deepcopy
import math
from time import monotonic, process_time
import numpy as np
from scipy.optimize import Bounds, direct, minimize
from scipy.spatial.transform import Rotation
from phase_ii.line_b.derivatives import right_derivatives
from phase_ii.line_b.exact import RAEE
from phase_ii.line_b.realtime import DeadlineReached
import phase_ii.line_b.search as frozen_search
from phase_ii.line_b.search import LIMIT, hierarchical_grid, trust_region
from frozen_search_wall import bounded, new_tree
from observation_sgd import ObservationSchaul

from native_bounds import canonicalize

def bound_rotvec(theta):
    values,excess=canonicalize(theta,LIMIT)
    return np.asarray(values,dtype=float),excess

class Arm:
    def __init__(self, name):
        self.name=name
        tomode,_,self.mode=name.partition('@')
        self.scope,self.local,*broad=tomode.split('--')
        if self.mode not in ('','RAEE','adaptive'):
            raise ValueError('unknown evaluator role')
        self.broad=broad[0] if broad else None
        self.theta=np.zeros(3)
        self.tracker=ObservationSchaul() if self.local in ('Schaul','SchaulFixed') else None
        self.explored=set()
        self.tree=new_tree()
        self.evaluator=RAEE()
        self.trace={}

    def step(self, prefix, meter, publish, frozen_loss):
        observation=len(prefix)
        support=(prefix[-1],) if self.scope=='current' else prefix
        costs=dict(frame_evaluations=0,objectives=0,frame_bounds=0,
                   derivative_frames=0,intra_frame_steps=0,quota_boundary=False)
        costs.update(first_candidate_wall_s=None, first_candidate_cpu_s=None, objective_wall_s=0., derivative_wall_s=0.,
                     objective_cpu_s=0., derivative_cpu_s=0., trust_accepted=0, trust_rejected=0, trust_decisions=[])
        costs.update(candidate_attempts=0, published_candidates=0, changed_publications=0,
                     first_changed_candidate_wall_s=None, first_changed_candidate_cpu_s=None)
        initial = (self.tracker.tracker.theta if self.tracker else self.theta).copy()
        first_wall,first_cpu=monotonic(),process_time()
        def observe_publish(theta):
            if self.tracker:
                costs['candidate_attempts']+=1
            if not publish(theta):
                return False
            if costs['first_candidate_wall_s'] is None:
                costs['first_candidate_wall_s']=monotonic()-first_wall
                costs['first_candidate_cpu_s']=process_time()-first_cpu
                costs['objectives_before_first']=costs['objectives']
                costs['derivatives_before_first']=costs['derivative_frames']
            costs['published_candidates']+=1
            if not np.array_equal(theta,initial):
                costs['changed_publications']+=1
                if costs['first_changed_candidate_wall_s'] is None:
                    costs['first_changed_candidate_wall_s']=monotonic()-first_wall
                    costs['first_changed_candidate_cpu_s']=process_time()-first_cpu
            return True
        best=float('inf')
        costs.update(roundoff_repairs=0,maximum_repair_rad=0.)
        solver='local:'+self.local
        def legal(theta):
            raw=np.asarray(theta,dtype=float)
            theta,excess=bound_rotvec(raw)
            if excess:
                costs.setdefault('first_boundary_repair',dict(solver=solver,raw=raw.tolist(),executed=theta.tolist()))
                costs['roundoff_repairs']+=1
                costs['maximum_repair_rad']=max(excess,costs['maximum_repair_rad'])
            return theta
        iterations_before=self.tracker.intra_observation_iterations if self.tracker else 0
        regions={}
        def loss(frame,theta):
            if self.mode in ('','adaptive'):
                # When the frozen measured curve certifies no positive net gain,
                # the adaptive policy falls back to the original exact evaluator.
                return meter.operation(frozen_loss,frame,theta)
            broad=solver.startswith('broad:')
            strategy='tile' if broad else ('fixed' if self.local=='SchaulFixed' else 'feature')
            key=(id(frame),strategy)
            if key not in regions:
                radius=float(np.nextafter(np.sqrt(3.)*LIMIT,np.inf)) if broad else .002
                center=np.zeros(3) if broad else (self.tracker.tracker.theta.copy() if self.tracker else self.theta.copy())
                regions[key]=meter.operation(self.evaluator.prepare_region,frame,center,radius,strategy)
                costs['raee_preparations']=costs.get('raee_preparations',0)+1
            region=regions[key]
            if (region.center.inv()*Rotation.from_rotvec(theta)).magnitude()>region.radius:
                costs['raee_fallbacks']=costs.get('raee_fallbacks',0)+1
                return meter.operation(frozen_loss,frame,theta)
            costs['raee_evaluations']=costs.get('raee_evaluations',0)+1
            return meter.operation(self.evaluator.exact_evaluate,frame,theta,region)
        def value(theta, candidate=False):
            nonlocal best
            if not np.isfinite(theta).all():
                raise ValueError('nonfinite native rotvec candidate')
            if np.any(np.abs(theta)>LIMIT):
                theta=legal(theta)
            terms=[]
            for frame in support:
                started,cpu=monotonic(),process_time()
                try: terms.append(loss(frame,theta))
                finally:
                    costs['objective_wall_s']+=monotonic()-started
                    costs['objective_cpu_s']+=process_time()-cpu
                costs['frame_evaluations']+=1
            costs['objectives']+=1
            result=math.fsum(terms)/len(terms)
            if candidate:
                costs['candidate_attempts']+=1
            if candidate and result<best and observe_publish(theta):
                best=result
                self.theta=np.asarray(theta).copy()
            return result
        def candidate(theta):
            return value(theta,candidate=True)
        def bound(lo,hi):
            center=(lo+hi)/2
            radius=float(np.nextafter(np.linalg.norm((hi-lo)/2),np.inf))
            values=[]
            for frame in support:
                values.append(meter.operation(self.evaluator.region_bound,frame,center,radius))
                costs['frame_bounds']+=1
            return float(np.nextafter(math.fsum(values)/len(values),-np.inf))
        def model(theta,*_):
            responses=[]
            for frame in support:
                started,cpu=monotonic(),process_time()
                try: responses.append(meter.operation(right_derivatives,self.evaluator,frame,theta))
                finally:
                    costs['derivative_wall_s']+=monotonic()-started
                    costs['derivative_cpu_s']+=process_time()-cpu
                costs['derivative_frames']+=1
            return np.mean([r.gradient for r in responses],axis=0), np.mean([r.hessian for r in responses],axis=0)
        class Adapter:
            pass
        adapter=Adapter()
        adapter.bound=bound
        adapter.right_model=model
        def direct_search():
            try:
                direct(candidate,[(-LIMIT,LIMIT)]*3,locally_biased=False,maxfun=1000000,maxiter=1000000)
            except SystemError as error:
                if isinstance(error.__cause__,DeadlineReached):
                    raise error.__cause__ from None
                raise

        try:
            if self.broad and (observation<=10 or observation in (20,40)):
                solver='broad:'+self.broad
                original_deadline=meter.deadline
                meter.deadline=(meter.clock()+original_deadline)/2
                try:
                    if self.broad=='Grid':
                        hierarchical_grid(candidate,self.theta,explored=self.explored)
                    elif self.broad=='DIRECT':
                        direct_search()
                    elif self.broad=='RegionBounded':
                        candidate(self.theta)
                        bounded(adapter,candidate,lambda:best,self.tree)
                    else:
                        raise ValueError('unknown broad strategy')
                except DeadlineReached:
                    costs['broad_slot_expired']=True
                finally:
                    meter.deadline=original_deadline
                    solver='local:'+self.local
            if self.local in ('Schaul','SchaulFixed'):
                while True:
                    result=self.tracker.step(observation,value,observe_publish)
                    if self.local=='SchaulFixed' or result is None or result['status']!='UPDATED' or np.linalg.norm(result['delta'])<=1e-8:
                        break

            elif self.local=='BOBYQA':
                import pybobyqa
                self.theta=bound_rotvec(self.theta)[0]
                pybobyqa.solve(candidate,self.theta.copy(),bounds=(np.full(3,-LIMIT),np.full(3,LIMIT)),
                             rhobeg=.05,rhoend=1e-6,maxfun=1000000,do_logging=False)
            elif self.local=='Powell':
                minimize(candidate,self.theta.copy(),method='Powell',bounds=Bounds([-LIMIT]*3,[LIMIT]*3),
                         options={'maxfev':1000000})
            elif self.local=='AnalyticalTrust':
                original_step = frozen_search._trust_step
                def timed_step(*args):
                    started,cpu=monotonic(),process_time()
                    try:
                        return original_step(*args)
                    finally:
                        costs['trust_model_solve_wall_s']=costs.get('trust_model_solve_wall_s',0.)+monotonic()-started
                        costs['trust_model_solve_cpu_s']=costs.get('trust_model_solve_cpu_s',0.)+process_time()-cpu
                frozen_search._trust_step=timed_step
                try:
                    trust_region(adapter,candidate,self.theta.copy(),observation,self.scope,costs['trust_decisions'])
                finally:
                    frozen_search._trust_step=original_step
            else:
                raise ValueError('unknown local strategy')
        except DeadlineReached:
            costs['quota_boundary']=True
            raise
        finally:
            if self.tracker is not None:
                costs['intra_frame_steps']=self.tracker.intra_observation_iterations-iterations_before
                costs['accepted_physical_observations']=self.tracker.tracker.accepted
                costs['intra_observation_iterations_total']=self.tracker.intra_observation_iterations
            costs['trust_accepted']=sum(r['status']=='accepted' for r in costs['trust_decisions'])
            costs['trust_rejected']=sum(r['status']=='rejected' for r in costs['trust_decisions'])
            self.trace[observation]=costs
