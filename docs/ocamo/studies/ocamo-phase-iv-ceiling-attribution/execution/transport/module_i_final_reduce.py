"""Apply the authenticated, frozen Module I reducer to the full accepted cohort."""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import mean,median
from tempfile import TemporaryDirectory
import json,tarfile
import numpy as np

def digest(bytes_):
    return sha256(bytes_).hexdigest()

def run(freeze_raw,source_raw,open_verified_result,check):
    freeze=json.loads(freeze_raw)
    freeze_sha=digest(freeze_raw)
    assert freeze['historical_test_authorized'] and freeze['status']=='FROZEN'
    assert freeze['population']['tracks']==108
    expected=freeze['sources']['original']
    assert (len(source_raw),digest(source_raw))==(expected['bytes'],expected['sha256'])
    identities=freeze['identities']
    with tarfile.open(fileobj=BytesIO(source_raw),mode='r:gz') as code:
        reducer_path='a_final_evaluate.py'
        paired_path='paired.py'
        worker=code.extractfile('phaseiv/'+reducer_path).read()
        paired=code.extractfile('phaseiv/'+paired_path).read()
    assert digest(worker)==identities['code'][reducer_path]
    assert digest(paired)==identities['code'][paired_path]
    paired_namespace={}
    exec(compile(paired,paired_path,'exec'),paired_namespace)
    start='def stable(trace,threshold):'
    reducer=worker.decode()
    assert reducer.count(start)==1
    tail=reducer[reducer.index(start):]
    saved={}
    def frozen_digest(path):
        return {'PRETEST_FREEZE.json':freeze_sha,'STAGE_V_FREEZE.json':identities['stage_v_sha256'],
                'STAGE_X_FREEZE.json':identities['stage_x_sha256'],
                'FINAL_SCIENTIFIC_SUMMARY.json':digest(saved['FINAL_SCIENTIFIC_SUMMARY.json']) if 'FINAL_SCIENTIFIC_SUMMARY.json' in saved else None}[Path(path).name]
    def capture(path,value):
        saved[Path(path).name]=(json.dumps(value,sort_keys=True,allow_nan=False,indent=2)+'\n').encode()
    with TemporaryDirectory(prefix='ocamo-iv-module-i-reduce-') as directory:
        root=Path(directory)
        def read(path):
            assert path.parent==root/'final'
            track=int(path.stem)
            evidence,raw=open_verified_result(track)
            assert evidence['status']=='INDEPENDENT_READBACK_COMPLETE' and evidence['trajectory']==track
            assert evidence['freeze_sha256']==freeze_sha
            expected=evidence['artifacts']['final/'+path.name]
            assert (len(raw),digest(raw))==(expected['bytes'],expected['sha256'])
            result=json.loads(raw)
            assert result['track']==track and result['freeze']==freeze_sha
            return result
        namespace=dict(root=root,check=check,read=read,defaultdict=defaultdict,mean=mean,median=median,np=np,
                       paired_scene_interval=paired_namespace['paired_scene_interval'],atomic_json=capture,
                       digest=frozen_digest,path=root/'PRETEST_FREEZE.json',stage_v_path=root/'STAGE_V_FREEZE.json',
                       stage_x_path=root/'STAGE_X_FREEZE.json',STAGE_R_STATUS=freeze['stage_r_status'],
                       freeze_sha=freeze_sha)
        exec(compile(tail,reducer_path+'::frozen_reducer','exec'),namespace)
    return saved
