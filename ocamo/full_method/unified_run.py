"""Run the fixed sequential benchmark using already provisioned CPU resources."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    root=a.root
    source=Path(__file__).resolve().parent
    python=sys.executable
    inventory='/workspace/results/ocamo/2026-11-09-full-method-gate-a/inventory-check/inventory.json'
    c0=Path('/workspace/results/ocamo/2026-11-13-support-preselection/preselection-streamed')
    data='/workspace/datasets/nuscenes-validation'
    upstream='/workspace/staging/ocamo/official'
    def run(name,script,*args):
        output=root/name
        if output.exists():
            raise FileExistsError(output)
        with (root/(name+'.log')).open('x') as log:
            subprocess.run([python,'-Bu',str(source/script),*map(str,args)],stdout=log,stderr=log,check=True)
        print('FINISHED',name,flush=True)
    run('checkpoints','scale_checkpoints.py','--roots',data,'/workspace/datasets/nuscenes','/workspace/datasets/nuscenes-trainval-smoke',
        '--audit',c0/'audit.json','--cached-labels',c0/'labels.json','--cached-classifier',c0/'classifier.json',
        '--output',root/'checkpoints')
    checkpoint=json.loads((root/'checkpoints/checkpoints.json').read_text())
    def benchmark(name,dataset,split,phase,model=None):
        args=['--inventory',inventory,'--dataset',dataset,'--split',split,'--phase',phase,'--output',root/name]
        args+=['--upstream',upstream] if dataset=='carla' else ['--dataroot',data]
        if model:args+=['--model',model]
        run(name,'short_benchmark.py',*args)
    benchmark('development-off','nuscenes','development','checkpoint')
    for row in checkpoint['checkpoints']:
        benchmark('development-'+row['checkpoint'],'nuscenes','development','checkpoint',
                  root/'checkpoints'/(row['checkpoint']+'-model.json'))
    selected=root/'checkpoints'/(checkpoint['selected']+'-model.json')
    benchmark('comparison-carla','carla','final','comparison')
    benchmark('comparison-off','nuscenes','final','comparison')
    benchmark('comparison-on','nuscenes','final','comparison',selected)
    # Final population and selected model are frozen before the sigma curves.
    benchmark('noise-off','nuscenes','final','noise')
    benchmark('noise-on','nuscenes','final','noise',selected)
    (root/'complete.json').write_text(json.dumps({'status':'EXECUTED','selected':checkpoint['selected'],
                    'source_base':'85f489a840a65bacbbe139b9781fc062faac58e0'})+'\n')


if __name__=='__main__':
    main()
