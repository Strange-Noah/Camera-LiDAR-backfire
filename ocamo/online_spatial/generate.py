"""Persist causal six-camera trajectories before corrected GPU inference."""
import argparse
import gzip
import hashlib
import json
import os
import pickle
import time
import uuid
from pathlib import Path
import numpy as np
from ocamo.full_method.core import camera_edges, extract_corners
from ocamo.online_spatial.integration import CHANNELS, SixCameraOnline, read_original


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def atomic_json(path,body):
    temporary=path.with_name(path.name+'.part')
    with temporary.open('w') as f:json.dump(body,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    temporary.replace(path)


def prepare_views(info):
    import cv2
    from scipy.spatial import KDTree
    lidar=Path(info['lidar_path'])
    if not lidar.is_file():raise FileNotFoundError(lidar)
    raw=np.fromfile(lidar,np.float32).reshape(-1,5)
    corners,_,stats=extract_corners(raw);frames={}
    for camera in CHANNELS:
        record=info['cams'][camera];path=Path(record['data_path'])
        if not path.is_file():raise FileNotFoundError(path)
        image=cv2.imread(str(path))
        if image is None:raise ValueError('Unreadable camera image: '+str(path))
        _,edges=camera_edges(image);y,x=np.where(edges)
        lc=np.eye(4);lc[:3,:3]=record['sensor2lidar_rotation'];lc[:3,3]=record['sensor2lidar_translation']
        frames[camera]={'lc':lc,'k':np.asarray(record['camera_intrinsics']),'shape':image.shape[:2],
            'corners':corners,'tree':KDTree(np.column_stack([x,y])) if len(x)>=10 else None,
            'camera_timestamp':record.get('timestamp',info['timestamp']),
            'invalid_reason':'NO_LIDAR_CORNERS' if not len(corners) else 'INSUFFICIENT_IMAGE_EDGES' if len(x)<10 else None}
    return frames


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs',type=Path,required=True);p.add_argument('--manifest-dir',type=Path,required=True)
    p.add_argument('--infos',type=Path,required=True);p.add_argument('--infos-sha256',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--output-budget-bytes',type=int,required=True)
    p.add_argument('--condition');p.add_argument('--scene-limit',type=int)
    a=p.parse_args();assert digest(a.infos)==a.infos_sha256
    core_path=Path(__file__).resolve().parents[1]/'full_method/core.py'
    assert digest(core_path)=='16e9b2f75ec883b3d597229d9209bbcc8d1ad6d831a22d94b6b7e77eea56524b', 'Frozen OCaMo core changed'
    provenance={'core_sha256':digest(core_path),'adapter_sha256':digest(Path(__file__).with_name('integration.py')),'generator_sha256':digest(Path(__file__)),'infos_sha256':a.infos_sha256}
    plan=json.loads(a.pairs.read_text());conditions=[]
    for row in plan['conditions']:
        if a.condition and row['name']!=a.condition:continue
        manifest=read_original(a.manifest_dir/row['manifest_filename'],row['manifest_sha256'],row['condition_id'])
        conditions.append((row,manifest['condition']))
    if not conditions:raise ValueError('No selected original condition')
    subset=conditions[0][1]['subset'];tokens=subset['sample_tokens'];scenes=subset['scene_tokens']
    assert all(b['subset']['sample_tokens']==tokens and b['subset']['scene_tokens']==scenes for _,b in conditions)
    with a.infos.open('rb') as f:source=pickle.load(f)
    infos=source['infos'] if isinstance(source,dict) else source
    by_token={r['token']:r for r in infos};assert set(tokens)<=set(by_token)
    grouped={}
    for token,scene in zip(tokens,scenes):grouped.setdefault(scene,[]).append(by_token[token])
    ordered=sorted(grouped,key=lambda s:min(r['timestamp'] for r in grouped[s]))
    if a.scene_limit:ordered=ordered[:a.scene_limit]
    a.output.mkdir(parents=True,exist_ok=True)
    used=sum(p.stat().st_size for p in a.output.rglob('*.json.gz'))
    completed_chunks=0;completed_samples=0
    for scene in ordered:
        observations=sorted(grouped[scene],key=lambda r:r['timestamp']);active=[]
        for row,body in conditions:
            target=a.output/row['name']/(scene+'.json.gz');receipt=target.with_suffix('.receipt.json')
            if receipt.exists():
                old=json.loads(receipt.read_text());assert old['condition_id']==row['condition_id'] and digest(target)==old['sha256'] and old['provenance']==provenance
                completed_chunks+=1;completed_samples+=old['samples'];continue
            if target.exists():raise ValueError('Incomplete existing scene output requires explicit recovery: '+str(target))
            active.append((row,body,SixCameraOnline(scene,body['cameras']),target,[]))
        if not active:continue
        for info in observations:
            frames=prepare_views(info)
            for row,body,tracker,target,records in active:
                states=tracker.observe(info['token'],info['timestamp'],frames)
                records.append({'sample_token':info['token'],'states':states})
        for row,body,tracker,target,records in active:
            document={'scene':scene,'condition_id':row['condition_id'],'original_manifest_sha256':row['manifest_sha256'],
                'provenance':provenance,'infos_sha256':a.infos_sha256,'timing':'observe-current/update-current/detect-current',
                'scene_samples':len(records),'records':records}
            compressed=gzip.compress(json.dumps(document,allow_nan=False,separators=(',',':')).encode(),mtime=0)
            if used+len(compressed)>a.output_budget_bytes:raise RuntimeError('Calibration output budget exceeded; no storage expansion authorized')
            target.parent.mkdir(parents=True,exist_ok=True);temporary=target.with_suffix('.part')
            if temporary.exists():temporary.rename(temporary.with_name(temporary.name+'.interrupted-'+uuid.uuid4().hex))
            with temporary.open('xb') as f:f.write(compressed);f.flush();os.fsync(f.fileno())
            temporary.rename(target);used+=len(compressed)
            receipt=target.with_suffix('.receipt.json');atomic_json(receipt,{'condition_id':row['condition_id'],'scene':scene,'sha256':digest(target),'bytes':len(compressed),'samples':len(records),'provenance':provenance})
            completed_chunks+=1;completed_samples+=len(records)
            progress={'status':'RUNNING','epoch':time.time(),'last_condition':row['name'],'last_scene':scene,'completed_chunks':completed_chunks,'total_chunks':len(conditions)*len(ordered),'sample_condition_states':completed_samples,'camera_observations':completed_samples*6,'bytes':used,'provenance':provenance}
            atomic_json(a.output/'progress.json',progress)
            print('COMPLETE',row['name'],scene,len(records),len(compressed),flush=True)
    atomic_json(a.output/'complete.json',{'status':'CALIBRATION_COMPLETE','conditions':len(conditions),'scenes':len(ordered),'completed_chunks':completed_chunks,'sample_condition_states':completed_samples,'camera_observations':completed_samples*6,'bytes':used,'provenance':provenance,'gpu_inference':'NOT_EXECUTED'})

if __name__=='__main__':main()
