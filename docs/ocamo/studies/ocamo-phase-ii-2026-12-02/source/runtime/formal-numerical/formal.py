"""Formal Phase II RC1 execution tranche. Durable results live on the original network volume."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
import multiprocessing
import subprocess
import sys
from time import time

import numpy as np

from phase_ii.archive import Archive
from phase_ii.common import Job, PROTOCOL, atomic_json, file_digest, population
from phase_ii.plan import matrix

ROOT = Path(sys.argv[1])
DEADLINE = int(sys.argv[2])
ARCHIVE = Path(sys.argv[3])
BASE = Path('/tmp/ocamo-phase-ii-rc1/base')
PILOT = Path('/workspace/results/phase-ii-pilot/ocamo-phase-ii-pilot-1796031702')
CANDIDATE = 'aeac5651f11be54328442e5425117a6552f44aa9595f65681713da7adbd02693'
POPULATION = file_digest(PROTOCOL / 'population.json')


def job_for(path, track, options):
    return Job(ROOT / path, {'track': asdict(track), 'source': CANDIDATE, 'population': POPULATION}, options)


def b2(partition, index):
    from phase_ii.line_b.exact import RAEE
    from phase_ii.line_b.runner import LoadedTrack
    from phase_ii.line_b.search import fixed_prefix

    track = population(partition)[index]
    source = LoadedTrack(Archive(ARCHIVE), track, RAEE())
    specs = [s for s in matrix()['B2-fixed'] if s['experiment'] not in {'B02','B05'}]
    results = {'accepted': 0, 'failed': 0, 'unexecuted': 0}
    for spec in sorted(specs, key=lambda s: s['prefix']):
        if time() + 90 >= DEADLINE:
            results['unexecuted'] += 1
            continue
        name = '{experiment}-T{prefix}-Q{calls}-S{global_share}'.format(**spec)
        job = job_for(Path('b2') / partition / str(index) / name, track, spec)
        def run(_):
            source.load_until(spec['prefix'])
            report = fixed_prefix(source.original, spec['experiment'], spec['prefix'], spec['calls'],
                                  cpu_seconds=65, broad_fraction=spec['global_share'])
            report['accounting'] = {k:v for k,v in report['accounting'].items() if isinstance(v,(int,float))}
            return report
        state = job.execute(run)
        complete = state['status'] == 'accepted' and state['output']['termination'] != 'CPU limit reached'
        results['accepted' if complete else 'failed'] += 1
    atomic_json(ROOT / 'b2' / partition / str(index) / 'summary.json',results)
    return results


def b1(index):
    from phase_ii.line_b.runner import run

    track = population('train',pilot=True)[index]
    spec = dict(frames=40, cpu_seconds=1200)
    job = job_for(Path('b1') / str(index), track, spec)
    def operation(_):
        result = run('B1',Archive(ARCHIVE),track,spec)['result']
        for frame in result['frames']:
            for cell in frame['result']:
                for key in ('candidate_sizes','tile_candidate_sizes'):
                    sizes = cell[key]
                    cell[key] = dict(count=len(sizes), maximum=max(sizes,default=0),
                                     mean=sum(sizes)/len(sizes) if sizes else None)
        return result
    result=job.execute(operation)
    return {k:result[k] for k in ('status','error','wall_seconds','cpu_seconds') if k in result}


def inspect_standard_lp(z, counts):
    from scipy import sparse
    from scipy.optimize import linprog
    from phase_ii.line_a.weight_space import frame_sums

    n=z.shape[1]
    objective=np.r_[np.zeros(n),-1.]
    response=sparse.hstack((-sparse.csc_matrix(z),np.ones((len(z),1))),format='csc')
    mass=frame_sums(counts)
    frame=sparse.hstack((mass,sparse.csr_matrix((len(counts),1))),format='csc')
    absolute_tolerance=1e-7
    results=[]
    for solver_tol in (None,1e-9):
        options={'time_limit':30.}
        if solver_tol is not None:
            options.update(primal_feasibility_tolerance=solver_tol,dual_feasibility_tolerance=solver_tol)
        fit=linprog(objective,A_ub=response,b_ub=np.zeros(len(z)),A_eq=frame,b_eq=counts,
                    bounds=[(0.,4.)]*n+[(None,None)],method='highs',options=options)
        record=dict(success=bool(fit.success),status=int(fit.status),message=str(fit.message),
                    iterations=int(fit.nit),solver_options=options,acceptance_tolerance=absolute_tolerance)
        if fit.success:
            weights,gamma=fit.x[:-1],fit.x[-1]
            rows=fit.ineqlin.marginals
            lower,upper=fit.lower.marginals,fit.upper.marginals
            stationarity=objective-response.T@rows-frame.T@fit.eqlin.marginals-lower-upper
            box=float(max(0.,-min(weights),max(weights)-4.))
            mass_error=np.asarray(mass@weights-counts)
            response_error=float(max(0.,gamma-min(z@weights)))
            dual=float(max(np.max(abs(stationarity)),rows.max(),-lower.min(),upper.max()))
            gap=float(abs(fit.fun-counts@fit.eqlin.marginals-4*upper[:-1].sum()))
            record.update(gamma=float(gamma),frame_mass_residuals=mass_error.tolist(),
                          bound_residual=box,response_residual=response_error,dual_residual=dual,gap=gap,
                          accepted=bool(max(np.max(abs(mass_error)),box,response_error,dual,gap)<=absolute_tolerance))
        results.append(record)
    return results


def a_numerical():
    from phase_ii.line_a.cloud import frozen_module, load_track
    from phase_ii.line_a.runner import _weights_at_window
    from phase_ii.line_a.weight_space import frame_sums
    from low_rank import self_test, max_margin, constrained_response

    self_test()
    archive=Archive(ARCHIVE)
    track=population('train',pilot=True)[0]
    data=frozen_module(BASE,'data')
    t=load_track(archive,track,archive.camera_metadata((track,)),data,'Xnew',held_out=True)
    history=json.loads((PILOT/'a0.json').read_bytes())['output']['windows']
    for end in (1,5,10,20,40):
        if time() + 120 >= DEADLINE:
            break
        job=job_for(Path('a-numerical') / f'T{end}',track,dict(prefix=end, solver='response-space-v1'))
        def operation(_):
            counts,p,z,teacher=_weights_at_window(t,0,end)
            frame_error=frame_sums(counts)@teacher-counts
            v=float(max(abs(frame_error),default=0))
            box=float(max(0.,-teacher.min(),teacher.max()-4.))
            gamma_o=float(min(z@teacher))
            alpha0=dict(objective=0.,gamma=gamma_o,max_frame_sum_error=v,max_box_error=box,
                        status='CERTIFIED_WITHIN_FROZEN_TOLERANCE' if max(v,box)<=1e-7 else 'ARCHIVED_TEACHER_VIOLATION')
            start=time()
            w,m=max_margin(z,counts,iterations=110)
            m.update(wall_seconds=time()-start, achieved_margin=float(min(z@w)))
            solutions={}
            if max(v,box)<=1e-7 and m['achieved_margin']>=gamma_o:
                for alpha in (.5,1.):
                    gamma=(1-alpha)*gamma_o+alpha*m['achieved_margin']
                    initial=(1-alpha)*teacher+alpha*w
                    start=time()
                    _, receipt=constrained_response(p,z,counts,teacher,initial,gamma,iterations=32)
                    receipt.update(gamma=gamma,wall_seconds=time()-start)
                    solutions[str(alpha)]=receipt
            return dict(alpha0=alpha0,M=m,C=solutions,standard_lp_diagnostic=inspect_standard_lp(z,counts) if end==40 else None,standard_rc1=history[(1,5,10,20,40).index(end)],
                        response_shape=list(p.shape),constraint_shape=list(z.shape))
        job.execute(operation)
    paths=sorted((ROOT/'a-numerical').glob('T*/checkpoint.json'))
    result={p.parent.name:json.loads(p.read_bytes())['state'] for p in paths}
    atomic_json(ROOT/'a-numerical'/'summary.json',result)
    return {k:v['status'] for k,v in result.items()}


def reference(partition,index):
    from phase_ii.line_b.runner import run
    track=population(partition)[index]
    options=dict(reference_calls=0,cpu_seconds=180)
    job=job_for(Path('reference-archive') / partition / str(index),track,options)
    state=job.execute(lambda _:run('reference',Archive(ARCHIVE),track,options))
    return {k:state[k] for k in ('status','error','wall_seconds','cpu_seconds') if k in state}


def a_learning_gate():
    result = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests',
                             '-p', 'test_line_a*.py'],
                            text=True,capture_output=True,timeout=120,check=False)
    state=dict(status='PARTIAL' if result.returncode==0 else 'FAILED',
               exit_code=result.returncode,
               remaining=['historical G0 parity','real full Jacobian/Hessian',
                          'optimizer/random state/multiplier restart parity'],
               output=(result.stdout + result.stderr)[-4000:])
    atomic_json(ROOT/'a-learning'/'gate.json',state)
    return state


from collections import defaultdict



def aggregate(root):
    tracks = {split: population(split) for split in ('train','validation')}
    results = defaultdict(dict)
    for receipt in sorted((root/'b2').glob('*/*/*/checkpoint.json')):
        split, index, case = receipt.parts[-4:-1]
        state = json.loads(receipt.read_bytes())['state']
        if state['status'] != 'accepted' or state['output']['termination'] == 'CPU limit reached':
            continue
        algorithm, prefix, calls, share = case.rsplit('-',3)
        payload = state['output']
        if not np.isfinite(payload['best_loss']):
            continue
        results[(split,prefix,calls,algorithm,share)][int(index)] = (
            payload['best_loss'],payload['accounting']['logical_frame_requests'],
            payload['accounting']['cpu_seconds'])
    output=[]
    for (split,prefix,calls,algorithm,share), batch in sorted(results.items()):
        base = results.get((split,prefix,calls,'B00','S0.5'),{})
        paired = sorted(batch.keys() & base.keys())
        by_scene = defaultdict(list)
        for i in paired:
            by_scene[tracks[split][i].scene].append(batch[i][0] - base[i][0])
        rng=np.random.default_rng(20261127)
        values=[np.asarray(by_scene[k]) for k in sorted(by_scene)]
        confidence=None
        if len(values) >= 2:
            draws=rng.integers(0,len(values),size=(2000,len(values)))
            cluster_sums=np.asarray([v.sum() for v in values])
            cluster_sizes=np.asarray([len(v) for v in values])
            sampled=cluster_sums[draws].sum(axis=1)/cluster_sizes[draws].sum(axis=1)
            confidence=np.quantile(sampled,[.025,.975]).tolist()
        output.append(dict(partition=split,prefix=prefix,calls=calls,method=algorithm,
                           global_share=share,ready_tracks=len(batch),expected_tracks=len(tracks[split]),
                           paired_tracks=len(paired),paired_scenes=len(values),
                           mean_loss_difference=float(np.mean([batch[i][0]-base[i][0] for i in paired])) if paired else None,
                           clustered_ci95=confidence,
                           mean_cpu_seconds=float(np.mean([x[2] for x in batch.values()]))))
    atomic_json(root/'B2_DEVELOPMENT_STATS.json',{'analysis':'Matched development loss versus B00; lower is better',
                                               'groups':output})


def main():
    launched=time()
    specs=[s for s in matrix()['B2-fixed'] if s['experiment'] not in {'B02','B05'}]
    pairs=[(p,i) for p in ('validation','train') for i in range(len(population(p)))]
    if len(pairs)!=108:
        raise RuntimeError('unexpected frozen development population')
    atomic_json(ROOT/'manifest.json',dict(candidate=CANDIDATE,population=POPULATION,
        archive=str(ARCHIVE),pilot=str(PILOT),work_deadline=DEADLINE,base_commit='1c8191b73eedd34561733a2536c5ff2b463bbba8',
        B2=dict(cases_per_track=specs,partitions={'validation':24,'train':84},
                gated_methods=['B02','B05']),
        B1=dict(track_count=12,frames=40), numerical=dict(track_count=1, prefix=[1,5,10,20,40])))
    state={'start_epoch':launched,'updated_epoch':launched,'B2':{},'B1':{},'Reference-archive':{},'A-numerical':None,'A-learning':None,
           'gated':{'A-learning':'requires historical G0 and real derivative / resume gate',
                    'B1-d':'requires full coordinate derivative gate',
                    'B12':'requires B1 correctness and B2 selection',
                    'B2-reference-new-search':'requires verified region bounds and separate receipts'}}
    with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(a_numerical):('A-numerical','first-track'),
                 pool.submit(a_learning_gate):('A-learning','gate'),
                 pool.submit(b1,0):('B1',0)}
        remaining=iter(pairs)
        reference_rows=iter(pairs)
        def enqueue_reference():
            item=next(reference_rows,None)
            if item is not None and time()+240<DEADLINE:
                futures[pool.submit(reference,*item)]=('Reference-archive','/'.join(map(str,item)))
        def enqueue_b2():
            item=next(remaining,None)
            if item is not None and time()+90<DEADLINE:
                futures[pool.submit(b2,*item)]=('B2','/'.join(map(str,item)))
        for _ in range(4):
            enqueue_b2()
        outstanding=set(futures)
        completed=set()
        while outstanding:
            future=next(as_completed(outstanding))
            outstanding.remove(future)
            completed.add(future)
            lane,key=futures[future]
            try:
                result=future.result()
            except Exception as error:
                result={'status':'failed','error':f'{type(error).__name__}: {error}'}
            if lane in {'A-numerical','A-learning'}:
                state[lane]=result
            else:
                state[lane][str(key)]=result
            new_job=None
            if lane=='B1' and key<11 and (key>0 or result.get('status')=='accepted') and time()+300<DEADLINE:
                new_job=pool.submit(b1,key+1)
                futures[new_job]=('B1',key+1)
            if lane=='B2':
                enqueue_b2()
            if lane in {'A-learning','Reference-archive'}:
                enqueue_reference()
            outstanding.update(f for f in futures if f not in completed)
            if lane=='B1':
                atomic_json(ROOT/'b1'/'summary.json',state['B1'])
            state['updated_epoch']=time()
            atomic_json(ROOT/'summary.json',state)
    state['finished_epoch']=time()
    atomic_json(ROOT/'summary.json',state)
    b2_done=sum(x.get('accepted',0) for x in state['B2'].values())
    b1_done=sum(x.get('status')=='accepted' for x in state['B1'].values())
    aggregate(ROOT)
    (ROOT/'REPORT.md').write_text(f'# Phase II first formal tranche\n\n'
      f'B2 completed {b2_done} of {108*len(specs)} scheduled cases. B1 completed {b1_done} of 12 tracks. '
      'A-numerical results are in the separate prefix receipts.\n\n'
      'See summary.json for measured failures and pending gated modules. This tranche contains development-track evidence.\n')


if __name__=='__main__':
    main()
