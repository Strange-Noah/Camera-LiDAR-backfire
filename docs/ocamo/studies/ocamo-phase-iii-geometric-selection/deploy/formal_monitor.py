"""Observe the corrected formal worker and stop only its bounded instance."""
from pathlib import Path
import runpy,json,time,subprocess
m=runpy.run_path('lease.py'); d=m['read']('delivery.json'); lease=m['read']('lease.json'); ssh=m['read']('ssh.json')
assert d['root']==lease['root'] and m['api']('GET','pods/'+d['id'])['name']==lease['name']
assert m['read']('REMOTE_GUARD-formal.json')['status']=='ARMED'
m['save']('verified-monitor-ready.json',dict(id=d['id'],at=time.time()))
while time.time()+45<lease['end']:
    try:
        if m['api']('GET','pods/'+d['id'])['status']=='EXITED':break
        for f in ('A_FORMAL_LIVE.json','VERIFIED_WORKER_DONE.json','A_FORMAL_TRAINING_DONE.json'):
            x=m['get_remote'](ssh,d['root'],f,timeout=8)
            if x:Path(f).write_bytes(x)
        if Path('VERIFIED_WORKER_DONE.json').is_file():break
    except (OSError,subprocess.SubprocessError,ValueError):pass
    time.sleep(15)
for _ in range(18):
    try:
        if m['stop_owned'](lease):
            m['save']('run-done.json',dict(status='EXITED'));break
    except (OSError,ValueError):pass
    time.sleep(4)
