"""Execution of the first frozen Validation shard on stateless Kaggle CPU."""
import ast
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic, time

from botocore.exceptions import ClientError
from member_ranges import rows

def digest(data):
    return hashlib.sha256(data).hexdigest()

def missing(error):
    return isinstance(error, ClientError) and error.response['Error'].get('Code') in ('NoSuchKey','404','NotFound')

def body(r2, bucket, ref):
    with r2.get_object(Bucket=bucket,Key=ref['key'])['Body'] as stream:
        data=stream.read(ref['bytes']+1)
    if len(data)!=ref['bytes'] or digest(data)!=ref['sha256']:
        raise ValueError('R2 manifest payload identity mismatch')
    return data

def restore(r2,bucket,root,spec,check):
    if shutil.disk_usage(root).free < 2*spec['logical_bytes']:
        raise RuntimeError('Insufficient Kaggle scratch capacity')
    for group in spec['groups'].values():
        check()
        record=group['record']; archive=record['object']
        entries=rows(body(r2,bucket,record['member_manifest']),record['member_manifest'],archive['bytes'],record['format'],set(group['members']))
        if set(entries)!=set(group['members']):
            raise ValueError('Frozen input member missing')
        for name, ref in entries.items():
            check()
            target=root/name
            target.parent.mkdir(parents=True,exist_ok=True)
            first=ref['offset']
            req={'Bucket':bucket,'Key':archive['key']}
            if record['format']=='tar':
                req['Range']=f"bytes={first}-{first+ref['bytes']-1}"
            response=r2.get_object(**req)
            if response['ContentLength']!=ref['bytes']:
                raise ValueError('Input length does not match accepted member')
            partial=target.with_suffix(target.suffix+'.partial')
            h=hashlib.sha256()
            with response['Body'] as stream, partial.open('wb') as dst:
                while chunk:=stream.read(2**20):
                    check()
                    h.update(chunk); dst.write(chunk)
            if partial.stat().st_size!=ref['bytes'] or h.hexdigest()!=ref['sha256']:
                raise ValueError('Input bytes do not match accepted member')
            partial.replace(target)

def bind_functions(source, names, namespace):
    """Reuse selected frozen functions, without executing the Test entry point."""
    tree=ast.parse(source.read_bytes(),filename=str(source))
    defs=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    if {f.name for f in defs}!=set(names):
        raise ValueError('Frozen worker functions unavailable')
    exec(compile(ast.Module(body=defs,type_ignores=[]),str(source),'exec'),namespace)

def run(r2, bucket, control, root, control_sha, run_id):
    limit=time()+control['work_seconds']
    start=monotonic()
    base=Path(__file__).parent
    runtime=root/'assets'
    outputs=root/'outputs'
    runtime.mkdir()
    outputs.mkdir()
    prefix=control['output_prefix']+'/'+control_sha
    session=prefix+'/sessions/'+run_id
    tasks=control['tasks']
    seen={key:'PENDING' for key in tasks}
    from importlib.metadata import version
    optional={'python':sys.version.split()[0],'packages':{k:version(k) for k in ('numpy','scipy','torch','Py-BOBYQA')},
              'cpu_affinity':sorted(os.sched_getaffinity(0)), 'scratch_bytes_at_start':shutil.disk_usage(root).free}
    if Path('/sys/fs/cgroup/memory.max').is_file():
        optional['memory_limit']=Path('/sys/fs/cgroup/memory.max').read_text().strip()
    def check():
        if time()>limit-45:
            raise TimeoutError('Qualification upload buffer reached')
    def put(key,data,content_type):
        try:
            r2.put_object(Bucket=bucket,Key=key,Body=data,IfNoneMatch='*',ContentType=content_type)
        except ClientError as e:
            if e.response['Error'].get('Code') not in ('PreconditionFailed','412'):
                raise
        ref={'key':key,'sha256':digest(data),'bytes':len(data)}
        body(r2,bucket,ref)
        return ref
    def encode(obj):
        return (json.dumps(obj,sort_keys=True,allow_nan=False)+'\n').encode()
    def verified(task):
        key=f'{prefix}/tasks/{task}/ACCEPTED.json'
        try:
            with r2.get_object(Bucket=bucket,Key=key)['Body'] as source:
                receipt=json.loads(source.read(100000))
        except ClientError as e:
            if missing(e): return False
            raise
        if receipt['task']!=task or receipt['control_sha256']!=control_sha:
            raise ValueError('Existing checkpoint has different qualification identity')
        for name,ref in receipt['outputs'].items():
            if ref['key']!=f'{prefix}/tasks/{task}/{ref["sha256"]}/{name}':
                raise ValueError('Existing checkpoint escapes qualification scope')
            body(r2,bucket,ref)
        seen[task]='ACCEPTED'
        return True
    def fetch(task,name):
        with r2.get_object(Bucket=bucket,Key=f'{prefix}/tasks/{task}/ACCEPTED.json')['Body'] as stream:
            receipt=json.loads(stream.read(100000))
        if receipt['control_sha256']!=control_sha or receipt['task']!=task:
            raise ValueError('Wrong source task receipt')
        ref=receipt['outputs'][name]
        if ref['key']!=f'{prefix}/tasks/{task}/{ref["sha256"]}/{name}':
            raise ValueError('Wrong source task object')
        target=outputs/(task+'-'+name)
        if not target.exists(): target.write_bytes(body(r2,bucket,ref))
        return target
    def commit(task, payload, artifacts=None):
        if task not in seen:
            raise ValueError('Task not authorized')
        files={'result.json':(encode(payload),'application/json')}
        for name,f in (artifacts or {}).items():
            if Path(name).name!=name: raise ValueError('Invalid output name')
            files[name]=(f.read_bytes(),'application/octet-stream')
        shipped={name:put(f'{prefix}/tasks/{task}/{digest(data)}/{name}',data,mime) for name,(data,mime) in files.items()}
        put(f'{prefix}/tasks/{task}/ACCEPTED.json',encode({'task':task,'control_sha256':control_sha,'outputs':shipped}),'application/json')
        seen[task]='ACCEPTED'
        print('Qualification checkpoint:',task,flush=True)
    try:
        put(session+'/STARTED.json',encode({'control_sha256':control_sha,'split':'validation','work_deadline':limit}),'application/json')
        for task in seen:
            verified(task)
        if any(s!='ACCEPTED' for s in seen.values()):
            restore(r2,bucket,runtime,control['inputs'],check)
            science(base,runtime,outputs,control_sha,seen,check,commit,fetch,optional)
    except Exception as error:
        optional['termination_exception_type']=type(error).__name__
        raise
    finally:
        summary={'status':'QUALIFICATION_PARTIAL','partition':'validation','task_status':seen,'control_sha256':control_sha,
                 'pending_within_shard':[k for k,v in seen.items() if v!='ACCEPTED'],
                 'joint_gate_remaining':control['joint_gate_remaining'],'historical_test_opened':False,
                 'pretest_freeze_published':False,'resume_prefix':prefix,'session_prefix':session,
                 'next_operation':'Start this same private bootstrap with Secrets and CPU; it reuses verified task outputs.',
                 'session_elapsed_s':monotonic()-start,'runtime_observations':optional}
        ref=put(session+'/NEXT_SESSION_HANDOFF.json',encode(summary),'application/json')
        Path('/kaggle/working/NEXT_SESSION_HANDOFF.json').write_bytes(encode({'r2_receipt':ref,**summary}))

def science(base,runtime,output,control_sha,seen,check,commit,fetch,optional):
    sys.path[:0]=[str(base/x) for x in ('phaseiv','support','Phase_II','base','')]
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from scipy.spatial import cKDTree
    import time as clock
    from dataclasses import asdict,replace
    from ocamo.full_method import core
    from phase_ii import archive as archive_module
    from phase_ii.common import population
    from phase_ii.line_a.cloud import X0_FIELDS
    from phase_ii.line_a.exact_cache import ExactTrackCache
    from phase_ii.line_a.online import ObservedFrame, measured_so3
    from phase_ii.line_a.responses import Response, validate_weights
    from phase_ii.line_a.training import standardize
    from phase_iii.diagnostics import descriptors
    from phase_iii.execution import RealTrack,array_save,atomic_json,digest
    from phase_iii.geometry import Bank, right_probe, signed_matrix, rotation_error
    from phase_iii.networks import ResponsePredictor,SetTransformer,weights
    from phase_iii.pilot import RADII
    from phase_iii.teacher import Domain,mirror
    from online_policy import model_dynamic
    from observation_source import exact_original_loss,online_source
    from online_ablation import MATRIX,dynamic_replay,offline_geometry
    from ceilings import search_attribution
    from pretest import FIXED_BANK_FRAMES

    W=runtime/'project-archives/2026-11-27-cloud-migration-v1'
    metadata=runtime/'datasets/nuscenes/v1.0-trainval'
    ctor=archive_module.Archive.__init__
    def init(self):
        ctor(self,W,metadata)
    archive_module.Archive.__init__=init
    prior=runtime/'results/phase-iii/ocamo-phase-iii-a-ii-1796187406'
    training=runtime/'results/phase-iii/ocamo-phase-iii-a-ii-1796206092'
    checkout=base/'base'
    item=population('validation')[0]
    cache=ExactTrackCache(prior/'stage-s/exact-cache','Xnew',{'phase_ii_module':digest(Path(ExactTrackCache.__init__.__code__.co_filename)),
                          'phase_iii_candidate':digest(base/'support/frozen_stage_s.py')})
    def missing():
        raise ValueError('Frozen exact cache was not restored')
    archived=cache.get(item,missing)
    with np.load(prior/'formal-heldout-cache/000.npz',allow_pickle=False) as data:
        np.testing.assert_array_equal(np.concatenate(archived.feature_ids),data['feature_ids'])
        archived=replace(archived,held_out=Response(*(data[k] for k in ('odd','even','counts','radii','scale_a','scale_c','gt_feature_loss'))))
    track=RealTrack('validation',0,checkout,loaded_track=archived,source=item)
    def frozen_module(checkout,name):
        path=checkout/'docs/ocamo/studies/conditional-ocamo-training-2026-11-27'/f'{name}.py'
        spec=importlib.util.spec_from_file_location(f'_phase_ii_frozen_{name}',path)
        module=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=module
        spec.loader.exec_module(module)
        return module
    stage_x=json.loads((training/'stage-vx-formal/STAGE_X_FREEZE.json').read_text())
    chosen=stage_x['winner']
    if stage_x['historical_test_used'] is not False or chosen['epoch']!=21 or chosen['temperature']!=0 or chosen['condition']['domain']!='W0' or chosen['condition']['input']!='Xnew':
        raise ValueError('N2 frozen model selection changed')
    control=json.loads((base/'phaseiv/conditional-v1.json').read_text())
    norms={k:tuple(np.asarray(x) for x in v) for k,v in json.loads((training/'A_FORMAL_NORMALIZATION.json').read_text()).items()}
    n3_step=json.loads((training/'A_FORMAL_N3_MIRROR.json').read_text())['selected']
    source=base/'phaseiv/a_final_evaluate.py'
    namespace=dict(root=output,freeze_sha=control_sha,np=np,time=clock,torch=torch,validate_weights=validate_weights,
        measured_so3=measured_so3,core=core,Bank=Bank,right_probe=right_probe,RADII=RADII,array_save=array_save,
        atomic_json=atomic_json,digest=digest,asdict=asdict,read=lambda p:json.loads(p.read_bytes()),check=check)
    bind_functions(source,{'causal','fixed_landscape','load_model'},namespace)
    load_model=namespace['load_model']
    n2=load_model(training/'N2/epoch-21.pt',chosen['sha256'],SetTransformer(194))
    n3=load_model(training/'N3/epoch-08.pt',json.loads((training/'N3/epoch-08.json').read_text())['checkpoint_sha256'],ResponsePredictor(194))
    c_path=W/control['member']
    cond=load_model(c_path,control['sha256'],frozen_module(checkout,'model').Predictor('M2',106))
    pack=torch.load(c_path,weights_only=True,map_location='cpu')
    scales=tuple(np.asarray(pack['preprocessing'][k]) for k in ('mean','std'))
    condition=dict(chosen['condition'],temperature=0)
    models={'N2':(condition,n2),'N3':(dict(input='Xnew',domain='W0',temperature=0.0),n3)}
    predictor=model_dynamic(track,models,frozen_module(checkout,'data'),norms,n3_step,{'model':cond,'normalization':scales},control['edge_support_px'])
    desc=torch.from_numpy(descriptors({'X0':archived.x0,**archived.modules},'Xnew',norms).astype('float32'))
    cond_desc=standardize(archived.x0,*scales)
    ar=track.archive
    def frames():
        for f,(pose,k,size,timestamp) in enumerate(track.geometry):
            check()
            packet=ar.packet(item,f,keys=tuple(dict.fromkeys((*X0_FIELDS,'image_edge_xy'))))
            frame=ObservedFrame(item.tokens[f],{n:packet[n] for n in X0_FIELDS},dict(intrinsics=k,image_size=size,image_edges=packet['image_edge_xy']),
                     pose,packet['xyz'],cKDTree(packet['image_edge_xy']))
            frame.observation_micros=timestamp
            frame.reference_x0=archived.x0[track.offsets[f]:track.offsets[f+1]]
            yield frame
    for name in ('Original OCaMo','Uniform','Numerical Oracle','Conditional v1','N2','N3'):
        task='I-online-'+name.replace(' ','-')
        if seen[task]=='ACCEPTED': continue
        states={}
        def choose(frame,theta,i):
            if name in ('Original OCaMo','Uniform'): return np.ones(len(frame.point_xyz)),{}
            if name=='Numerical Oracle':return archived.teacher[track.offsets[i]:track.offsets[i+1]],{}
            return predictor(frame,theta,i,name)
        def capture(i,frame,before,w,after):
            if name=='N2':
                file=output/f'state-{i:02}.npz'
                array_save(file,weights=w,theta_before_rad=before,theta_after_rad=after,feature_ids=archived.feature_ids[i])
                states[file.name]=file
        trace=namespace['causal'](frames(),choose,track.gt,original_scalar=name=='Original OCaMo',capture=capture if name=='N2' else None)
        commit(task,{'split':'validation','trajectory':0,'arm':name,'trace':trace},states)

    def fixed(frame):
        obj=track.frame(frame); a,b=track.offsets[frame:frame+2]
        with torch.no_grad():
            n2_w=weights(n2(desc[a:b]),None,beta=0,temperature=0).numpy()
            q=signed_matrix(n3(desc[a:b]).double().numpy(),archived.response.radii,archived.response.scale_a,archived.response.scale_c)
            n3_w,_=mirror(q,Domain(np.zeros(b-a,dtype=bool)),16,n3_step)
            c=cond(cond_desc[a:b],torch.as_tensor([b-a])).numpy()
        return obj,{'Uniform':np.ones(b-a),'Numerical Oracle':obj['teacher'],'Conditional v1':c,'N2':n2_w,'N3':n3_w}

    for frame in FIXED_BANK_FRAMES:
        task=f'I-bank-{frame:02}'
        if seen[task]=='ACCEPTED':continue
        check()
        obj,values=fixed(frame)
        result=namespace['fixed_landscape'](track,obj,values,0,frame)
        commit(task,{'split':'validation','trajectory':0,'frame':frame,'bank':result},{'matrix.npz':output/result['matrix']['path']})

    # Do not overlap these runs with offline work. The replay itself controls observation availability.
    timestamps,load=online_source(track,ar,item,before_open=lambda _:check())
    def predict(frame,state,index):return predictor(frame,state,index,'N2')
    for share, modes in ((0.02,('end_to_end','optimizer_only','kernel_ready_end_to_end')),
                         (0.05,('end_to_end','optimizer_only','kernel_ready_end_to_end')),
                         (None,('kernel_ready_end_to_end',))):
        for mode in modes:
            if mode=='kernel_ready_end_to_end':
                if 'ready' not in locals(): ready=tuple(load(i) for i in range(40))
                load_for_run=ready.__getitem__
            else:
                load_for_run=load
            for arm in MATRIX[share]:
                task=f'II-{int((share or 0)*100):02}-{mode}-{arm}'
                if seen[task]=='ACCEPTED': continue
                check()
                trace=offline_geometry(dynamic_replay(timestamps,load_for_run,predict,exact_original_loss,arm_name=arm,share=share,mode='end_to_end' if mode=='kernel_ready_end_to_end' else mode,check=check),track.gt)
                if len(trace)!=40: raise ValueError('Incomplete physical observation population')
                commit(task,{'split':'validation','trajectory':0,'share':share,'timing':mode,'arm':arm,'trace':trace})

    # Offline throughput check: identical actual Validation matrix per task, with capped BLAS threads.
    task='resources-offline-1234'
    if seen[task]!='ACCEPTED':
        from concurrent.futures import ThreadPoolExecutor
        from resource import getrusage,RUSAGE_SELF
        source_matrix=fetch('I-bank-00','matrix.npz')
        if source_matrix.is_file():
            with np.load(source_matrix,allow_pickle=False) as f: matrix=f['feature_losses']
        else:
            m=archived.response.odd[:min(4013,len(archived.response.odd))]
            matrix=np.asarray(m,dtype=np.float64)
        matrix=matrix.reshape((matrix.shape[0],-1))
        vec=np.ones(matrix.shape[1])
        report={}
        with threadpool_limits(limits=1):
            for worker in (1,2,3,4):
                check()
                begun=monotonic()
                with ThreadPoolExecutor(worker) as pool:
                    vals=list(pool.map(lambda _:float((matrix@vec).sum()),range(24)))
                if not np.allclose(vals,vals[0],rtol=1e-12,atol=1e-12):raise ValueError('Mismatched benchmark work')
                report[str(worker)]={'jobs':24,'seconds':monotonic()-begun,'process_peak_rss_kib':getrusage(RUSAGE_SELF).ru_maxrss}
        commit(task,{'scope':'offline real matrix rescoring throughput only','results':report,'cpu_affinity':sorted(os.sched_getaffinity(0))})

    from approximate_groups import fit_tree,apply_tree
    from response_neighbors import module_balanced
    from descriptor_qualification import profile,samples,representatives
    from phase_iii.diagnostics import VARIANTS
    from ceilings import exact_descriptor_groups,aggregate_groups,grouped_margin,grouped_response_approximation,geometric_ceiling
    from local_probe import matched_local_probe
    from matched_bank import score_matched_bank
    from cumulative import prefix_preference
    if seen['III-development-neighbors']!='ACCEPTED':
        check()
        path=output/'descriptor-profile.json'
        profile(prior,training/'A_FORMAL_NORMALIZATION.json',path)
        commit('III-development-neighbors',json.loads(path.read_bytes()))
    train=None
    trees={}
    for f in FIXED_BANK_FRAMES:
        task=f'III-ceiling-{f:02}'
        if seen[task]=='ACCEPTED':continue
        if train is None:
            train,_,_=samples(prior,'train',track_ordinals=representatives('train',14))
            for name in ('X0','Xphysics','Xnew'):
                widths=[2*train[m].shape[1] for m in VARIANTS[name]]
                trees[name]=(widths,fit_tree(module_balanced(descriptors(train,name,norms),widths),depth=8,min_population=8))
        check()
        with np.load(fetch(f'I-bank-{f:02}','matrix.npz'),allow_pickle=False) as bank:
            ids=np.array(bank['feature_ids']); loss=np.array(bank['feature_losses']); rotations=np.array(bank['rotations_rad'])
        obj=track.frame(f)
        np.testing.assert_array_equal(ids,obj['id'])
        errors=np.rad2deg(rotation_error(track.gt,rotations))
        a,b=track.offsets[f:f+2]
        raw={'X0':archived.x0[a:b],**{name:val[a:b] for name,val in archived.modules.items()}}
        configs={'Free':np.arange(b-a)}
        for variant,(widths,tree) in trees.items():
            x=descriptors(raw,variant,norms)
            configs[variant+':exact']=exact_descriptor_groups(x.astype(np.float32))
            configs.update({f'{variant}:approximate:{i}':g for i,g in apply_tree(module_balanced(x,widths),tree,levels=(2,4,6,8)).items()})
        computed={}; report={}; witnesses={}
        for name,group in configs.items():
            check()
            _, first, inv=np.unique(group,return_index=True,return_inverse=True)
            signature=first[inv].astype('<i8').tobytes()
            if signature in computed:
                report[name]={'equivalent_constraints_to':computed[signature]}
                continue
            computed[signature]=name
            response,inverse,counts=aggregate_groups(obj['p'],group)
            signed,_,_=aggregate_groups(obj['b'],group)
            target=obj['p']@obj['teacher']
            fit=grouped_response_approximation(response,counts,target,max_steps=20,tolerance=1e-7,check=check)
            q_weight=fit.pop('weight')[inverse]
            m=grouped_margin(signed,counts,seconds=1)
            m_weight=m.weight[inverse]
            entry={'response_qp':fit,'local_lp':{'lower':m.lower,'upper':m.upper,'solver':m.solver,'primal_residual':m.primal_residual},
                   'held_out_minimum':{'R':float((obj['bh']@q_weight).min()),'M':float((obj['bh']@m_weight).min())},'geometry':{}}
            for eps in (0.5,1.0,2.0):
                near=errors<=eps
                nearest=np.array([int(errors.argmin())])
                solved=geometric_ceiling(loss,near,group,nearest,tolerance=track.tolerance['absolute']*len(ids),seconds=1,check=check)
                w=solved.pop('weight')
                witness=f'w{len(witnesses):03}'
                witnesses[witness]=w
                entry['geometry'][str(eps)]={**solved,'weight_array':witness,'held_out_hard_min':float((obj['bh']@w).min())}
            report[name]=entry
        target=output/f'certificate-{f:02}.npz'
        array_save(target,feature_ids=ids,**witnesses)
        commit(task,{'scope':'bounded full-bank Validation witness qualification','frame':f,'configurations':report,
                     'solver_work_bounds':{'lp_seconds':1,'response_steps':20,'response_tolerance':1e-7}},
               {'witnesses.npz':target})

    for f in FIXED_BANK_FRAMES:
        task=f'II-matched-{f:02}'
        if seen[task]=='ACCEPTED':continue
        check()
        with np.load(fetch(f'I-bank-{f:02}','matrix.npz'),allow_pickle=False) as bank, np.load(fetch('I-online-N2',f'state-{f:02}.npz'),allow_pickle=False) as state:
            np.testing.assert_array_equal(bank['feature_ids'],state['feature_ids'])
            rotations=np.array(bank['rotations_rad']); loss=np.array(bank['feature_losses']); w=np.array(state['weights']); initial=np.array(state['theta_before_rad'])
        obj=track.frame(f)
        _,prepared=load(f)
        results={}; candidates={}
        for arm in ('Q','T'):
            candidates[arm],results[arm]=matched_local_probe(prepared,w,initial,arm,0.023165933,check)
        tolerance=track.tolerance['absolute']*len(w)+track.tolerance['relative']*abs(float(loss[int(np.argmin(rotation_error(track.gt,rotations)))]@w))
        match=score_matched_bank(rotations,loss,w,candidates,lambda theta:obj['evaluator'].terms(obj['camera'],theta)[1],
                         track.gt,tolerances={eps:tolerance for eps in (0.5,1.0,2.0)},check=check)
        commit(task,{'frame':f,'scope':'same online-state fixed weights and initial rotation','optimizers':results,
                     'attribution':match['per_method'],'new_evaluations':match['new_evaluations']})

    task='II-cumulative-shared-validation'
    if seen[task]!='ACCEPTED':
        with np.load(fetch('I-bank-00','matrix.npz'),allow_pickle=False) as bank:
            rotations=np.array(bank['rotations_rad'])
        errors=np.rad2deg(rotation_error(track.gt,rotations))
        def trace_rows():
            for f in range(40):
                check()
                obj=track.frame(f)
                with np.load(fetch('I-online-N2',f'state-{f:02}.npz'),allow_pickle=False) as state:
                    np.testing.assert_array_equal(state['feature_ids'],obj['id'])
                    w=state['weights'].copy()
                values=[]
                for rotation in rotations:
                    check()
                    values.append(float(w@obj['evaluator'].terms(obj['camera'],rotation)[1]))
                yield np.asarray(values)
        result=prefix_preference(trace_rows(),errors,thresholds=(0.5,1.,2.),
                        tolerance=lambda i,eps,mode: track.tolerance['absolute']*int(track.offsets[i+1]-track.offsets[i]))
        commit(task,{'scope':'Validation shared frame-0 bank, all 40 observations with archived online-state weights','prefixes':result})
