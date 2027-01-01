from cloud import *
import subprocess,re,shutil
from concurrent.futures import ThreadPoolExecutor
dst=HERE/'results'
def archive():
 iv=inventory()
 keys=[k for k in iv if not k.startswith('delivery/')]
 def fetch(k):
  b=get(P+k);assert len(b)==iv[k]
  return k,b
 with ThreadPoolExecutor(5)as pool:out=dict(pool.map(fetch,keys))
 assert len(out)==110
 for k,v in out.items():
  assert not any(x in v.lower()for x in [b'x-amz-signature=',b'x-amz-credential=',b'aws_secret_access_key=',b'authorization: bearer ']),k
 done=json.loads(out['done.json'])
 assert done['verified'] and done['grant_deleted'] and not done['missing']
 rec=json.loads(out['host-readback.json']);assert rec['objects']==done['objects']
 summary=json.loads(out['summary.json']);assert summary['files']==rec['files'] and len(rec['files'])==38
 for k,h in rec['files'].items():assert sha(out['tasks/'+k+'.json.gz'])==h
 billing=json.loads(Path('charges.json').read_bytes())
 assert billing['budget_checked']and billing['by_id']==404 and billing['guard_removed']
 additions={'delivery/'+k:(HERE/k).read_bytes()for k in ['charges.json','log.jsonl','audit.py','tabulate_screen.py','figures.py','restore.py','bill.py','check_release.py','archive.py']}
 additions.update({'delivery/tables/'+p.name:p.read_bytes()for p in dst.iterdir() if p.suffix in ('.csv','.svg')or p.name in ('audit.json','forecast.json')})
 with ThreadPoolExecutor(5)as pool:list(pool.map(lambda k:put(P+k,additions[k]),additions))
 out.update(additions)
 reg=dict(schema='sgr-paired-01-v1',prefix=P,source=REV,registration=json.loads(out['spec.json'])['registration'],run=TAG,
  prior_commit='d16fb51c381fa010c6a1b8843729c6386a964f69',access='OCaMo authorized controller only. Restricted sensors stay under the original license. No signed links stored.',
  objects={k:meta(b)for k,b in sorted(out.items())},inputs='binding/tracks.json + binding/raw.json + binding/cal-source.json. Range references only. Original objects unchanged.',
  recovery='python3 ops/restore.py r2.json',review='Train-inner 72..83; no validation, test or training.')
 b=pretty(reg);ref=put(P+'delivery/registry-'+sha(b)[:16]+'.json',b)
 (dst/'r2.json').write_bytes(pretty(ref))
 (dst/'manifest.json').write_bytes(b)
 verdict=json.loads(subprocess.check_output([sys.executable,'restore.py',dst/'r2.json']))
 (dst/'recovery.json').write_bytes(pretty(verdict))
 a=json.loads(out['admission.json'])
 (dst/'environment.txt').write_bytes(out['environment.txt'])
 parity=json.loads(out['parity.json'])
 calib=[dict(track='T%02d'%(int(i)-71),frame=int(j)+1,**{k:v for k,v in row.items()if k not in ('point_id','subset_new','subset_ref')})for i,r in parity.items() for j,row in r['probes'].items()]
 env={k:done[k]for k in ('steps','python','kernel','processor','network','memory.peak','memory.max','cpu.stat','cpu.max','r2_clock_diff_s','slots','aligned','missing','grant_deleted','stage','wall_s') if k in done}
 env['allowed_cpu_count']=len(done['allowed_cpus'])
 env.update(billing=billing,clock_isolated=True,admission={k:a[k]for k in ('speed','jobs','parity')},trials={k:dict(seconds=v['seconds'],active=v['threads']['active_ticks'],after=v['threads']['after'])for k,v in a['trials'].items()},historical=calib,
   synthetic=json.loads(out['tests.json']),cpu_fraction_launch=(done['steps']['launch']['user_s']+done['steps']['launch']['system_s'])/2/done['steps']['launch']['wall_s'])
 (dst/'resources.json').write_bytes(pretty(env))
 ops=dst/'ops';ops.mkdir(exist_ok=True)
 for k,b in json.loads(out['source.json'])['ops'].items():
  if k in ('bind.py','hist.py','discover.py','lookup_assets.py'):
   b=b.split("if __name__==")[0].split('def probe():')[0].rstrip()+'\n'
  (ops/k).write_text(b)
 for k in ['restore.py','audit.py','tabulate_screen.py','figures.py','bill.py','check_release.py','archive.py']:shutil.copyfile(HERE/k,ops/k)
 print(ref,verdict)
if __name__=='__main__':archive()
