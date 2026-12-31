"""Regenerate the aggregate synthetic check without publishing raw traces."""
import json,sys,subprocess,tempfile
from pathlib import Path
here=Path(__file__).resolve().parent

def command(program,*args):
    return json.loads(subprocess.check_output([sys.executable,here/program,*args],timeout=120))

def remove_times(x):
    if isinstance(x,dict):
        return {k:remove_times(v) for k,v in x.items() if k not in
                ('static_s','seconds','kernel_s','bank_s','lp_s','qp_s')}
    if isinstance(x,list):
        return [remove_times(i) for i in x]
    return x

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        runs=[Path(tmp)/name for name in ['a','b']]
        for p in runs:
            command('run.py','--synthetic','--out',p)
        for f in runs[0].glob('*.json'):
            if f.name!='complete.json':
                if remove_times(json.loads(f.read_bytes()))!=remove_times(json.loads((runs[1]/f.name).read_bytes())):
                    raise RuntimeError('non timing difference '+f.name)
        a=[command('readback.py',p,'synthetic') for p in runs]
        start=json.loads((runs[0]/'start.json').read_bytes())
        b=dict(kind='synthetic_only',verified_runs=a,non_timing_outputs_equal=True,
               tests=command('tests.py',runs[0]),python=start['python'],packages=start['versions'],
               opencv=start['opencv'],code=start['source_sha256'])
        print(json.dumps(b,indent=2,sort_keys=True))
