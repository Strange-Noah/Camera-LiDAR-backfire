"""Private metadata join and archive routing. Only previously admitted training scenes."""
from collections import defaultdict,Counter
from pathlib import Path
import tempfile,tarfile,io,json,gzip
import numpy as np
from prepare_v import CAM,rigid,motion,rows
from cloudio import ensure,enc,fetch,persist,progress,digest
from panel import select,matrix,perturbation,blind,key

def metadata(root,source):
    wanted=set('scene log sample sample_data calibrated_sensor ego_pose'.split())
    with tarfile.open(mode='r|gz',fileobj=io.BytesIO(fetch(source))) as archive:
        for m in archive:
            k=Path(m.name).stem
            if m.isfile() and k in wanted and 'v1.0-trainval/' in m.name:
                import shutil
                with (root/k).open('wb') as out:shutil.copyfileobj(archive.extractfile(m),out)
                wanted.remove(k)
    ensure(not wanted,'trainval metadata')
def prepare(job):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        metadata(root,job['meta'])
        read=lambda name:rows(root/name)
        approved=json.loads(fetch(job['positive']))
        ensure(approved['release']=='trainval' and approved['scope']=='OExCa-V02-development' and
               approved['historical_test_excluded'] is True,'positive source')
        permitted=approved['scenes']
        ensure(isinstance(permitted,dict) and len(permitted)>=120,'positive floor')
        legacy=job['legacy'];ensure(len(legacy)==18,'legacy')
        ensure(set(permitted).isdisjoint(legacy) and len(permitted)==699,'development disjointness')
        names={r['token']:r for r in read('scene') if r['token'] in legacy or r['token'] in permitted}
        ensure(set(names)==set(legacy)|set(permitted),'trainval join')
        logs={r['token']:r for r in read('log') if r['token'] in {x['log_token'] for x in names.values()}}
        samples={r['token']:r for r in read('sample') if r['scene_token'] in names}
        sequences={}
        for s,x in names.items():
            t=x['first_sample_token'];chain=[]
            while t:
                ensure(t not in chain and samples[t]['scene_token']==s,'sample chain')
                chain.append(t);t=samples[t]['next']
            ensure(39<=len(chain)==x['nbr_samples']<=41 and chain[-1]==x['last_sample_token'],'sequence')
            if s in legacy:
                subset=legacy[s]['tokens']
                ensure(len(subset)==40 and [t for t in chain if t in set(subset)]==subset,'historical frame order')
                chain=subset
            sequences[s]=chain
        linked={t:{} for chain in sequences.values() for t in chain}
        ensure(len(linked)==sum(map(len,sequences.values())),'duplicate sample')
        streams=(*CAM,'LIDAR_TOP')
        for r in read('sample_data'):
            t=r['sample_token']
            if t not in linked or not r['is_key_frame']:continue
            c=r['filename'].split('/')[-2]
            if c in streams:
                ensure(c not in linked[t] and r['filename'].startswith('samples/'+c+'/'),'stream')
                linked[t][c]=r
        ensure(all(set(m)==set(streams) for m in linked.values()),'sensor coverage')
        cal={r['token']:r for r in read('calibrated_sensor')}
        def mount(r):return cal[r['calibrated_sensor_token']]
        base={};ext={}
        for s,x in names.items():
            log=logs[x['log_token']];desc=x['description'].lower()
            r=dict(log=key('log',x['log_token']),frames=len(sequences[s]),release='trainval',approved_dev=True,
                   streams=7,location=log['location'],night='night' in desc,rain='rain' in desc,
                   rig=key('rig',[[mount(linked[sequences[s][0]][c])[k] for k in ('translation','rotation','camera_intrinsic')] for c in streams]))
            if s in legacy:base[s]=dict(r,split=legacy[s]['split'])
            else:ext[s]=dict(r,m135=bool(permitted[s].get('m135',False)))
        base_logs={r['log'] for r in base.values()}
        new_logs={r['log'] for r in ext.values()}
        ensure(len(new_logs)==50 and not base_logs.intersection(new_logs),'approved log coverage')
        pop=select(base,ext)
        for s,r in pop.items():
            r['id']=digest(('OExCa_Vote_v0.1|'+s).encode()) if s in legacy else key('scene',s)
        blind_pop={r['id']:r for r in pop.values()}
        events=matrix(blind_pop)
        needed={linked[t][c]['ego_pose_token'] for s in pop for t in sequences[s] for c in streams}
        ego={r['token']:r for r in read('ego_pose') if r['token'] in needed}
        def pose(r):
            x=ego[r['ego_pose_token']];ensure(x['timestamp']==r['timestamp'],'clock')
            return rigid(x)
        progress(job,'joined',logs=len({r['log'] for r in pop.values()}),scenes=len(pop))
        by_archive=defaultdict(list);candidate={}
        expected={digest(linked[t][c]['filename'].encode())[:32]:s for s in pop for t in sequences[s] for c in streams}
        ensure(len(expected)==sum(len(sequences[s])*7 for s in pop),'duplicate members')
        coverage=Counter()
        for part,source in sorted(job['names'].items()):
            data=fetch(source)
            ensure(len(data)%16==0,'name table')
            for i in range(0,len(data),16):
                z=data[i:i+16].hex()
                if z in expected:
                    s=expected[z];ensure(candidate.setdefault(s,part)==part,'scene crosses packages')
                    coverage[s]+=1
        ensure(all(coverage[s]==7*len(sequences[s]) for s in pop),'archive coverage')
        route={};score={};anchors={};datasets={}
        for i,(s,row) in enumerate(pop.items()):
            uid=row['id'];chain=sequences[s]
            by_archive[candidate[s]].append(uid)
            route[uid]=[[linked[t][c]['filename'] for t in chain] for c in streams]
            geo={}
            if s in legacy:
                for ch,x in legacy[s]['by_cam'].items():
                    g=x['geo_id']
                    if g not in geo:geo[g]=json.loads(gzip.decompress(fetch(job['geometry'][g])))['records']
            packets=[];X={};original={}
            for j,t in enumerate(chain):
                l=linked[t]['LIDAR_TOP'];A=rigid(mount(l));L=pose(l);obs=[]
                for ch in CAM:
                    r=linked[t][ch];B=rigid(mount(r));K=mount(r)['camera_intrinsic']
                    Y=np.linalg.inv(B)@A;M=motion(A,L,pose(r))
                    ensure(np.allclose(X.setdefault(ch,Y),Y,rtol=0,atol=1e-8),'rig drift')
                    if s in legacy:
                        old=legacy[s]['by_cam'][ch];rec=geo[old['geo_id']][j]
                        h=rec['states'][ch]
                        ensure(rec['sample_token']==t and h['camera_timestamp']==r['timestamp'] and h['timestamp']==l['timestamp'],'legacy identity')
                        ensure(np.allclose(K,old['K'][j],rtol=0,atol=1e-8),'intrinsics')
                        q=np.eye(4);q[:3,:3]=h['injected_Q']
                        ensure(np.allclose(original.setdefault(ch,q[:3,:3]),q[:3,:3],rtol=0,atol=1e-9),'fixed perturbation')
                        ensure(np.max(abs(np.linalg.inv(M)@np.linalg.inv(Y)@q-h['perturbed_camera2lidar']))<1e-5,'coordinate chain')
                    obs.append([K,M.tolist(),r['timestamp'],l['timestamp']])
                packets.append(obs)
            ensure(np.all(np.diff(np.array([[z[2:] for z in a] for a in packets]),axis=0)>0),'time order')
            labels={};inputs={}
            for k,ch in enumerate(CAM):
                for j in range(int(s not in legacy),14):
                    task=key('episode',uid,ch,j);q=perturbation(j,original.get(ch))
                    ensure(task in events,'event identity')
                    labels[task]=dict(q=q.tolist(),camera=k,j=j)
                    inputs[task]=dict(camera=k,anchor=blind(X[ch],[r[k] for r in packets],q),observation=key('obs',uid,ch))
            datasets[uid]=dict(index=i,anchors=persist(job['out'][i]['anchors'],enc(inputs)),
                               truth=persist(job['out'][i]['truth'],enc(labels)),
                               tasks={u:v['camera'] for u,v in inputs.items()})
            if i%6==0:progress(job,'inputs',scenes=i+1)
        routes={}
        for part,ids in by_archive.items():
            routes[part]=dict(ids=ids,**persist(job['routes'][part],enc({uid:route[uid] for uid in ids})))
        return dict(population=blind_pop,inputs=datasets,routes=routes,events=len(events),states=8*sum(v[-1] for v in events.values()),
               new_logs=len({r['log'] for r in pop.values() if r['split']=='extension'}))
