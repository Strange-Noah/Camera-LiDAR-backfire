"""Verify source inventory and emit a private runtime binding. No resource requests."""
import os,sys,json,time
from plan import *
from stage import MOTION

def inventory():
    files=sorted(ROOT.glob('*.py'))+[ROOT/'manifest.json',PILOT/'inputs.py',PILOT/'diagnostic.py',
         PILOT/'requirements.txt',BASE/'check_design.py']
    entries={str(p.relative_to(BASE)):sha(p.read_bytes()) for p in files}
    for name in ('unified_iii/ls11/lsclock.py','unified_iii/original.py'):
        p=UP/name
        if not p.is_file():
            p=BASE/p.name
        entries['../'+name]=sha(p.read_bytes())
    return dict(base=SOURCE,plan_sha=sha(enc(make())),files=entries)
def verify():
    insist(json.loads((ROOT/'manifest.json').read_bytes())==make(),'schedule')
    insist(json.loads((ROOT/'source.json').read_bytes())==inventory(),'code drift')
def bind(a):
    from data import validate_cal,load_grant
    insist(0<=time.time()-a.t0<15120,'start time')
    for i in TRACKS:
        g=load_grant(a.grants,a.index,i)
        insist(g['expiry']==a.t0+15120,'grant expiry')
        if i in a.clock:
            insist('packets' in g['meta'] and all('pc'+str(j) in g['objects'] for j in range(N)),'cold data')
    if a.clock:
        insist(sha((a.grants/'motion.py').read_bytes())==MOTION,'motion source')
    if a.cal:
        insist(sha(a.cal.read_bytes())==a.cal_sha,'calibration digest')
        validate_cal(json.loads(a.cal.read_bytes()))
    else:
        insist(a.cal_sha is None,'orphan digest')
    insist(len(set(a.clock))==len(a.clock) and set(a.clock)<=set(CLOCK_TRACKS),'clock scope')
    if not a.partial:
        insist(a.cal and set(a.clock)==set(CLOCK_TRACKS),'missing inputs')
    x=dict(mode='partial' if a.partial else 'screen',t0=a.t0,stop_at=a.t0+15120,
           clock_tracks=a.clock,registration=REG,index=a.index,plan=sha(enc(make())),
           grants=str(a.grants.resolve()),cache=str(a.cache.resolve()),out=str(a.out.resolve()),
           cal=str(a.cal.resolve()) if a.cal else None,cal_sha=a.cal_sha)
    with a.settings.open('xb') as f:
        f.write(enc(x))
if __name__=='__main__':
    import argparse
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--settings',type=Path)
    p.add_argument('--t0',type=int)
    for name in ('grants','cache','out','cal'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--cal-sha')
    p.add_argument('--index')
    p.add_argument('--clock',type=int,nargs='*',default=list(CLOCK_TRACKS))
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    verify()
    if not args.check:
        bind(args)
    print('verified',sha(enc(make())))
