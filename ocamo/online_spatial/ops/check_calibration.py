"""Admission of completed causal trajectories; no sensor loading or computation."""
import argparse,gzip,hashlib,json
from pathlib import Path

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def check(plan,manifests,calibration):
    from ocamo.online_spatial.integration import read_original,CHANNELS
    rows=[]
    for row in plan['conditions']:
        manifest=read_original(manifests/row['manifest_filename'],row['manifest_sha256'],row['condition_id'])
        body=manifest['condition'];population=body['subset'];expected=dict(zip(population['sample_tokens'],population['scene_tokens']))
        seen=set();provenance=None;last_by_scene={};observations=0
        for chunk in sorted((calibration/row['name']).glob('*.json.gz')):
            receipt=json.loads(chunk.with_suffix('.receipt.json').read_text());assert sha(chunk)==receipt['sha256'] and receipt['condition_id']==row['condition_id']
            data=json.loads(gzip.decompress(chunk.read_bytes()));assert data['condition_id']==row['condition_id'] and data['original_manifest_sha256']==row['manifest_sha256']
            assert data['timing']=='observe-current/update-current/detect-current' and data['scene_samples']==len(data['records'])
            if provenance is None:provenance=data['provenance']
            assert data['provenance']==provenance==receipt['provenance']
            for i,record in enumerate(data['records'],1):
                token=record['sample_token'];assert token not in seen and expected[token]==data['scene'];seen.add(token)
                states=record['states'];assert set(states)==set(CHANNELS)
                for camera,state in states.items():
                    assert state['sample_token']==token and state['scene']==data['scene'] and state['camera']==camera and state['observation_index']==i
                    assert state['injected_Q']==body['cameras'][camera]['Q']
                    assert state['timestamp']>last_by_scene.get((data['scene'],camera),-1)
                    last_by_scene[(data['scene'],camera)]=state['timestamp'];observations+=1
        rows.append({'name':row['name'],'samples':len(seen),'expected_samples':len(expected),'scenes':len({s for s,c in last_by_scene}),'camera_observations':observations,'status':'PASS' if seen==set(expected) else 'INCOMPLETE','provenance':provenance})
    return {'status':'PASS' if len(rows)==25 and all(r['status']=='PASS' for r in rows) else 'INCOMPLETE','conditions':rows,'gpu_prediction_gate':'REQUIRED_SEPARATELY'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['pairs','manifests','calibration','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();result=check(json.loads(a.pairs.read_text()),a.manifests,a.calibration)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(result['status'])
    if result['status']!='PASS':raise SystemExit(2)

if __name__=='__main__':main()
