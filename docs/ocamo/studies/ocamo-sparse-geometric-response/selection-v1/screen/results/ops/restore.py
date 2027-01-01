"""Credential-free entry point. Use only from the authorized controller. No new Pod."""
from pathlib import Path
import os,sys,hashlib,json,subprocess,tempfile
from concurrent.futures import ThreadPoolExecutor
from cloud import P,B,s,sha,meta,enc,get,REV
def load_registered(ref):
 assert ref['key'].startswith(P)
 b=get(ref['key'],ref['sha256'])
 assert len(b)==ref['bytes']
 return json.loads(b)
def main():
 os.umask(0o077)
 assert __debug__
 reg=load_registered(json.loads(Path(sys.argv[1]).read_bytes()))
 assert reg['source']==REV and reg['prefix']==P
 def one(k):
  obj=reg['objects'][k];b=get(P+k,obj['sha256']);assert meta(b)==obj
  return k,b
 with ThreadPoolExecutor(5)as pool:out=dict(pool.map(one,reg['objects']))
 info=json.loads(out['spec.json'])
 assert meta(out['source.json'])==info['code']and sha(out['spec.json'])==json.loads(out['lease.json'])['freeze']
 for k,h in info['inputs'].items():assert meta(out['binding/'+k])==h
 d=json.loads(out['done.json']);assert d['verified']and not d['missing']and d['grant_deleted']
 for k,h in d['objects'].items():assert meta(out[k])==h
 assert sha(out['binding/cal.json'])==json.loads(out['settings.json'])['cal_sha']
 assert sha(out['binding/cal-source.json'])==json.loads(out['binding/cal.json'])['source_sha256']
 spec=json.loads(out['source.json'])
 with tempfile.TemporaryDirectory()as tmp:
  path=Path(tmp);base=path/'src';tasks=path/'tasks';tasks.mkdir()
  for k,v in spec['source'].items():
   p=base/k;assert p.resolve().is_relative_to(base.resolve())and meta(v.encode())==spec['manifest'][k]
   p.parent.mkdir(exist_ok=True,parents=True);p.write_text(v)
  for k,v in out.items():
   if k.startswith('tasks/'):
    p=tasks/Path(k).name;p.write_bytes(v)
    a=json.loads(out['verified/'+p.name+'.json']);assert a['sha256']==sha(v)
  assert len(list(tasks.glob('*.json.gz')))==38
  def call(*argv):
   subprocess.run([sys.executable,*argv],cwd=base/'screen',check=True,stdout=subprocess.DEVNULL)
  call('freeze.py','--check')
  call('readback.py',tasks,path/'recomputed.json','--cal-sha',sha(out['binding/cal.json']))
  q=json.loads((path/'recomputed.json').read_bytes())
  assert q==json.loads(out['summary.json'])and not q['missing']and len(q['files'])==38
  assert json.loads(out['host-readback.json'])['files']==q['files']
  print(json.dumps(dict(verified=len(out),tasks=len(q['files']),summary_sha=sha(out['summary.json']),anchors=q['anchors'],source=REV),sort_keys=True))
if __name__=='__main__':main()
