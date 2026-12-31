"""Start inside the one disposable container."""
import email.utils,hashlib,json,os,sys,time,urllib.request as u,zlib
from pathlib import Path
os.umask(0o077)
root=Path('/tmp/sgr72')
root.mkdir(mode=0o700)
os.chdir(root)
url=os.environ.pop('SGR_JOB')
h=os.environ.pop('SGR_DIGEST')
for i in range(3):
    try:
        with u.urlopen(url,timeout=15) as f:
            skew=time.time()-email.utils.parsedate_to_datetime(f.headers['Date']).timestamp()
            assert abs(skew)<15
            raw=f.read()
        assert hashlib.sha256(raw).hexdigest()==h
        break
    except Exception:
        if i==2:sys.exit(24)
        time.sleep(2)
job=json.loads(zlib.decompress(raw))
job['clock_skew_s']=skew
del url,raw
exec(compile(job.pop('worker'),'worker.py','exec'),{'job':job,'__name__':'__main__'})
