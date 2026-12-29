"""Single-user controller for the explicitly approved d28a Mac launch only."""
from pathlib import Path
import fcntl,os,sys,time,json,traceback,subprocess
from cloudio import enc,ensure,digest
import admission

def exclusive(file):
    try:fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return False
    return True

def run(dispatch,retry,argv):
    ensure(argv==['d28a',admission.POSITIVE] and os.environ.get('OCAMO_HOST_MODE')=='approved-mac-d28a','d28a Mac scope')
    base=Path(os.environ['OCAMO_RUN_DIRECTORY']).resolve()
    ensure(Path(__file__).resolve().parent==base/'V0.2' and base.stat().st_uid==os.getuid(),'local controller directory')
    os.umask(0o077)
    lock=(base/'d28a.lock').open('a+')
    if not exclusive(lock):
        print('ALREADY_RUNNING',flush=True);return
    def mark(state,**details):
        data=dict(revision=os.environ['OCAMO_REVISION'],state=state,pid=os.getpid(),clock=time.time(),**details)
        tmp=base/'controller.tmp'
        tmp.write_bytes(enc(data));tmp.replace(base/'controller.json')
        print(state,details,flush=True)
    if (base/'controller.json').exists():
        prev=json.loads((base/'controller.json').read_bytes())
        ensure(prev['revision']==os.environ['OCAMO_REVISION'],'local revision mismatch')
        if prev['state']=='SCORES_PERSISTED':return
    mark('START')
    try:
        manifest=json.loads((base/'code.json').read_bytes())
        ensure(manifest['revision']==os.environ['OCAMO_REVISION'],'code revision')
        for name,sha in manifest['files'].items():
            ensure(digest((base/name).read_bytes())==sha,'local file changed')
        try:subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except OSError:print('IDLE_SLEEP_UNGUARDED',flush=True)
        def resume():
            mark('RESUME')
            dispatch(*argv)
        retry('controller',resume)
        mark('SCORES_PERSISTED')
    except Exception as exc:
        frames=[[Path(f.filename).name,f.lineno] for f in traceback.extract_tb(exc.__traceback__)[-8:]]
        reason=str(exc) if type(exc)==ValueError and len(str(exc))<64 and all(c.isalnum() or c in ' -_' for c in str(exc)) else ''
        mark('HALTED',kind=type(exc).__name__,frames=frames,reason=reason)
        raise SystemExit(1) from None
    finally:lock.close()
