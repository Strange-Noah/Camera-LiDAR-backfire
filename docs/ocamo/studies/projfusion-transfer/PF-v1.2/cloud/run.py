"""Private worker entry. Short-lived object URLs enter via stdin, never in logs.
python cloud/run.py compile | coverage | select_metadata
"""
import json
from pathlib import Path
import runpy
import sys

def main(job):
    if job not in {'compile','coverage','select_metadata'}:
        raise ValueError('unknown job')
    args=json.load(sys.stdin)
    injected={'links':args['links'],'outlinks':args['outlinks']}
    here=Path(__file__).resolve().parent
    if job=='compile':
        prev=here.parent.parent/'PF-v1.0'
        injected.update(prepare=(here.parent/'prepare_offline.py').read_text(),
                        requirements=(prev/'requirements-target.txt').read_text(),
                        manifest=json.loads((prev/'artifacts.json').read_text()),
                        modules={f:(here.parent/f).read_text() for f in ('check_gpu.py','pf_backend.py')})
    elif job=='coverage':
        injected['group']=args['group']
        assert len(injected['group'])==285
    runpy.run_path(str(here/(job+'.py')),init_globals=injected,run_name='__main__')

if __name__=='__main__':main(sys.argv[1])
