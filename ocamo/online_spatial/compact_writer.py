"""B64 OrderedWriter queue/snapshot/failure semantics with compact output commit.

Only _commit and storage adaptation differ from the original validated throughput
candidate. Model execution, input tensors and frame-specific geometry stay in the
parent. Successful queue drain is mandatory before condition completion.
"""
import io,json,os,time
import numpy as np
from analysis.throughput.writer import OrderedWriter as B64OrderedWriter
from environment.bevfusion.experiments.experiment_manifest import atomic_bytes,atomic_json,digest

def validate_committed(root,token,recovery_id):
    receipt=json.loads((root/(token+'.receipt.json')).read_text())
    assert receipt['token']==token and receipt['recovery_id']==recovery_id and digest(root/(token+'.npz'))==receipt['sha256']
    import hashlib
    g=receipt['geometry']
    with (root/'geometry.jsonl').open('rb') as f:f.seek(g['offset']);line=f.read(g['bytes'])
    assert hashlib.sha256(line).hexdigest()==g['sha256']
    record=json.loads(line);assert record['token']==token and record['recovery_id']==recovery_id and len(record['cameras'])==6
    return receipt


class CompactWriter(B64OrderedWriter):
    def __init__(self,root,recovery_id,condition_id,tokens,used,budget,depth=2,execution=None):
        self.root=root;self.recovery_id=recovery_id;self.condition_id=condition_id
        self.tokens=tuple(tokens);self.used=used;self.budget=budget
        self.execution=execution
        super().__init__(None,depth=depth)

    def _commit(self,index,token,payload,reused):
        started=time.perf_counter();serialize=0.
        if index!=self.next_index or self.tokens[index]!=token:raise ValueError('Unordered compact prediction commit')
        target=self.root/(token+'.npz');receipt=self.root/(token+'.receipt.json')
        if not reused:
            if target.exists() or receipt.exists():raise ValueError('Refusing to overwrite prediction')
            assert payload['geometry']['token']==token
            tick=time.perf_counter();buffer=io.BytesIO()
            np.savez_compressed(buffer,boxes=payload['boxes'],scores=payload['scores'],labels=payload['labels'])
            data=buffer.getvalue();serialize=time.perf_counter()-tick
            geometry=(json.dumps({'recovery_id':self.recovery_id,**payload['geometry']},separators=(',',':'))+'\n').encode()
            reserved=((len(data)+4095)//4096)*4096+((len(geometry)+4095)//4096)*4096+8192
            if self.used+reserved>self.budget:raise RuntimeError('Prediction budget exhausted; storage expansion prohibited')
            atomic_bytes(target,data)
            # Receipt publishes both payload and geometry only after their fsync.
            with (self.root/'geometry.jsonl').open('ab') as f:
                offset=f.tell();f.write(geometry);f.flush();os.fsync(f.fileno())
            import hashlib
            atomic_json(receipt,{'recovery_id':self.recovery_id,'original_condition_id':self.condition_id,'token':token,'sha256':digest(target),'execution':self.execution,'committed_epoch':time.time(),'geometry':{'offset':offset,'bytes':len(geometry),'sha256':hashlib.sha256(geometry).hexdigest()}})
            self.used+=reserved
        atomic_json(self.root/'progress.json',{'recovery_id':self.recovery_id,'committed':index+1,'total':len(self.tokens),'token':token,'epoch':time.time(),'reused':reused})
        self.next_index+=1;self.times.append({'index':index,'serialization_seconds':serialize,'commit_seconds':time.perf_counter()-started,'reused':reused})
        print('PREDICTION_COMMITTED',index,token,flush=True)
