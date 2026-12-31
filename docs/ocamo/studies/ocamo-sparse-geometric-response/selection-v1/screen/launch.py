"""Single-host task runner. The controller owns provider timeout, upload and release."""
import os,time,sys,subprocess,json
from pathlib import Path
from plan import *
from readback import read

def validate(s):
    insist(s['plan']==sha(enc(make())) and s['registration']==REG,'plan binding')
    insist(0<=time.time()-s['t0']<15120 and 0<s['stop_at']-s['t0']<=15120,'authority window')
    insist(s['mode'] in ('screen','partial') and set(s['clock_tracks'])<=set(CLOCK_TRACKS),'scope')
    if s['mode']=='screen':
        insist(s.get('cal_sha') and set(s['clock_tracks'])==set(CLOCK_TRACKS),'full inputs required')
    for k in ('grants','out','cache'):
        insist(Path(s[k]).is_absolute(),'absolute path')
    if s.get('cal_sha'):
        insist(sha(Path(s['cal']).read_bytes())==s['cal_sha'],'calibration')
    index=json.loads((Path(s['grants'])/'index.json').read_bytes())
    insist(set(index)==set(map(str,TRACKS)) and sha((Path(s['grants'])/'index.json').read_bytes())==s['index'],'grant scope')
def launch(settings,receipt):
    s=json.loads(settings.read_bytes())
    validate(s)
    bench=json.loads(receipt.read_bytes())
    insist(bench['settings_sha']==sha(settings.read_bytes()) and bench['parity'],'admission check')
    lanes=bench['cpus'][:bench['jobs']]
    insist(1<=len(lanes)<=2 and len(set(lanes))==len(lanes) and
           set(lanes)<=os.sched_getaffinity(0),'pinning')
    out=Path(s['out'])
    out.mkdir(exist_ok=True,mode=0o700,parents=True)
    def rem():
        return s['stop_at']-time.time()
    def run(batch,slots):
        todo=list(batch);running={}
        try:
            while todo or running:
                if rem()<=0:
                    raise TimeoutError('controller cutoff')
                for cpu in slots:
                    if cpu in running:
                        p,task=running[cpu]
                        if p.poll() is None:
                            continue
                        insist(p.returncode==0,'worker failed '+task['id'])
                        read(out/(task['id']+'.json.gz'),task,s.get('cal_sha'))
                        del running[cpu]
                    if not todo:
                        continue
                    task=todo.pop(0)
                    key=task['id']
                    fp=out/(key+'.json.gz')
                    if fp.exists():
                        insist(s.get('accepted',{}).get(key)==sha(fp.read_bytes()),'unverified prior file')
                        read(fp,task,s.get('cal_sha'))
                        continue
                    insist(key not in s.get('accepted',{}),'restore accepted file before restart')
                    cmd=[sys.executable,str(ROOT/'worker.py'),key,'--cpu',str(cpu),'--stop-at',str(int(s['stop_at']))]
                    for k in ('grants','cache','out','index'):
                        cmd+=['--'+k,s[k]]
                    if s.get('cal_sha'):
                        cmd+=['--cal',s['cal'],'--cal-sha',s['cal_sha']]
                    running[cpu]=(subprocess.Popen(cmd,env=dict(os.environ,SCREEN_SOLVER='one')),task)
                time.sleep(.15)
        finally:
            for p,_ in running.values():
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        p.kill();p.wait()
    # Finish both isolated blocks before starting ANY parallel work.
    run([a for a in tasks() if a['kind']=='clock' and a['track'] in s['clock_tracks']],lanes[:1])
    run([a for a in tasks() if a['kind']=='fixed'],lanes)
if __name__=='__main__':
    import fcntl
    os.umask(0o077)
    setting=Path(sys.argv[1])
    with setting.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        launch(setting,Path(sys.argv[2]))
