"""Durable, read-only Runpod inventory watcher. This program cannot acquire Pods."""
import argparse,fcntl,json,os,signal,time,tomllib,urllib.request
from datetime import datetime,timezone
from pathlib import Path

# Ampere and the Ada family used by the accepted Spatial runtime. Each new model
# still needs the unchanged zero-prediction gate; Blackwell is deliberately absent.
COMPATIBLE=('NVIDIA GeForce RTX 4090','NVIDIA GeForce RTX 3090','NVIDIA A40',
 'NVIDIA RTX A5000','NVIDIA RTX A6000','NVIDIA L4','NVIDIA L40')

def candidates(rows,region='EU-RO-1',ceiling=.89):
    found=[]
    for g in rows:
        rate=g.get('price',{}).get('secure')
        if g.get('id') not in COMPATIBLE or not g.get('secure') or g.get('memory',0)<24 or rate is None or rate>ceiling:continue
        if not any(x.get('id')==region and x.get('availability') in ('LOW','MEDIUM','HIGH') for x in (g.get('dataCenters') or [])):continue
        found.append({'id':g['id'],'hourly_usd':rate,'vram_gb':g['memory'],'region':region})
    return sorted(found,key=lambda g:(g['id']!=COMPATIBLE[0],g['hourly_usd']))

def atomic(path,body):
    temporary=path.with_suffix('.part')
    with temporary.open('w') as f:json.dump(body,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    temporary.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state-dir',type=Path,required=True);p.add_argument('--hours',type=float,default=24);p.add_argument('--interval',type=float,default=30);p.add_argument('--once',action='store_true');a=p.parse_args()
    if not 0<a.hours<=48 or a.interval<30:raise ValueError('Bounded 48h maximum; minimum30s interval')
    a.state_dir.mkdir(parents=True,exist_ok=True)
    with (a.state_dir/'watcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        started=time.time();deadline=started+a.hours*3600;stopped=[]
        for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stopped.append(True))
        polls=0;last=[]
        while time.time()<deadline and not stopped and not (a.state_dir/'STOP').exists():
            event={'at':datetime.now(timezone.utc).isoformat(),'epoch':time.time(),'pid':os.getpid(),'deadline_epoch':deadline,'mode':'READ_ONLY_NO_ACQUISITION','poll':polls}
            try:
                key=os.environ.get('RUNPOD_API_KEY') or tomllib.loads((Path.home()/'.runpod/config.toml').read_text())['apikey']
                request=urllib.request.Request('https://api.runpod.io/v2/catalog/gpus?include=AVAILABILITY&product=POD',headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
                with urllib.request.urlopen(request,timeout=20) as response:rows=json.load(response)['gpus']
                last=candidates(rows);event.update(status='MONITORING',candidates=last,acquisition_enabled=False)
            except Exception as error:event.update(status='READ_ERROR',error_type=type(error).__name__)
            with (a.state_dir/'events.jsonl').open('a') as log:log.write(json.dumps(event)+'\n');log.flush()
            atomic(a.state_dir/'heartbeat.json',event);polls+=1
            if a.once:break
            until=min(deadline,time.time()+a.interval)
            while time.time()<until and not stopped and not (a.state_dir/'STOP').exists():time.sleep(min(1,max(0,until-time.time())))
        atomic(a.state_dir/'finished.json',{'status':'STOPPED' if stopped or (a.state_dir/'STOP').exists() else 'DEADLINE_REACHED' if not a.once else 'ONE_POLL_COMPLETE','at':time.time(),'polls':polls,'pid':os.getpid(),'acquisition_enabled':False})

if __name__=='__main__':main()
