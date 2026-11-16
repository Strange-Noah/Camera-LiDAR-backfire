"""Focused CPU test of reused B64 queue plus compact output commit."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from ocamo.online_spatial.compact_writer import CompactWriter,validate_committed

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    for depth in [0,2]:
        out=a.output/('depth'+str(depth));out.mkdir();expected={}
        writer=CompactWriter(out,'test-recovery','test-condition',['A','B','C'],0,1024**2,depth)
        for index,token in enumerate(['A','B','C']):
            boxes=(np.arange(18,dtype=np.float32).reshape(2,9)+index)/100;scores=np.array([.2,.8],np.float32);labels=np.array([index,index+1],np.int16)
            geometry={'token':token,'cameras':[{'channel':str(c),'camera2lidar':(np.eye(4)*(index+c+1)).tolist()} for c in range(6)]}
            expected[token]={'boxes':boxes.copy(),'scores':scores.copy(),'labels':labels.copy(),'geometry':json.loads(json.dumps(geometry))}
            writer.submit(index,token,{'boxes':boxes,'scores':scores,'labels':labels,'geometry':geometry})
            boxes[:]=-999;geometry['cameras'][0]['camera2lidar'][0][0]=-999
        writer.finish();assert writer.next_index==3
        for token in ['A','B','C']:
            receipt=json.loads((out/(token+'.receipt.json')).read_text());assert receipt['sha256']==hashlib.sha256((out/(token+'.npz')).read_bytes()).hexdigest()
            validate_committed(out,token,'test-recovery')
            with np.load(out/(token+'.npz'),allow_pickle=False) as result:assert all(np.array_equal(result[k],expected[token][k]) for k in ['boxes','scores','labels'])
            g=receipt['geometry']
            with (out/'geometry.jsonl').open('rb') as f:f.seek(g['offset']);line=f.read(g['bytes'])
            assert hashlib.sha256(line).hexdigest()==g['sha256'] and json.loads(line)['cameras']==expected[token]['geometry']['cameras']
        assert json.loads((out/'progress.json').read_text())['committed']==3
        replay=CompactWriter(out,'test-recovery','test-condition',['A','B','C'],0,1024**2,2)
        for index,token in enumerate(['A','B','C']):replay.submit(index,token,None,reused=True)
        replay.finish();assert replay.next_index==3
        try:validate_committed(out,'A','foreign-recovery')
        except AssertionError:pass
        else:raise AssertionError('Foreign cached prediction admitted')
    failed=a.output/'budget-failure';failed.mkdir();writer=CompactWriter(failed,'R','C',['X'],0,1,2)
    try:
        writer.submit(0,'X',{'boxes':np.zeros((0,9),np.float32),'scores':np.zeros(0,np.float32),'labels':np.zeros(0,np.int16),'geometry':{'token':'X','cameras':[]}})
        writer.finish()
    except RuntimeError:
        try:writer.finish()
        except RuntimeError:pass
    else:raise AssertionError('Writer failure did not reach parent')
    assert not (failed/'X.receipt.json').exists()
    result={'status':'PASS','scope':'CPU storage/queue only; not GPU prediction equivalence','array_identity_depth0_vs2':'PASS','six_camera_per_token_snapshot':'PASS','geometry_receipt_readback':'PASS','verified_cache_replay_and_foreign_rejection':'PASS','commit_order_and_drain':'PASS','budget_failure_propagation':'PASS'}
    (a.output/'check.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
