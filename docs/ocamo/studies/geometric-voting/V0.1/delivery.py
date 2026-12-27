"""Publish an immutable R2 receipt after independently reading the pinned public release."""
import json,sys,re
import control as c
from cloudio import digest,enc,ensure
from pathlib import Path
def main():
    c.connect()
    verified=json.load(sys.stdin)
    rev=verified['commit']
    ensure(re.fullmatch('[a-f0-9]{40}',rev) and verified['github_readback'] is True,'readback')
    for k,sha in verified['files'].items():
        ensure('/' not in k and not k.startswith('.'),'name')
        ensure(digest(Path(__file__).with_name(k).read_bytes())==sha,'published content')
    for k in ('objects.tsv','README.md','pressure.json','bench.py','audit.py','control.py','pressure_stats.py'):
        ensure(k in verified['files'],'required entry')
    verified.update(prefix=c.base,project='OCaMo',phase='geometric-voting V0.1 P1',
      source='de6d5743d924daff3b538ba91d8b0ba8cd893185',audit='1a48552a73efd62520bc863338cf691f1f1dd40f',
      url='https://github.com/Strange-Noah/Camera-LiDAR-backfire/tree/'+rev+'/docs/ocamo/studies/geometric-voting/V0.1',
      episodes=168,frames=6720,scientific_evaluation=False,scope='two fit scenes',controller='foreground',
      terminal={})
    for tag in ['p0','front','cpu0','cpu1','check']:
        p=c.ref('v01-'+tag+'-1228a')
        r=c.receipt('v01-'+tag+'-1228a')
        ensure(not c.s.list_objects_v2(Bucket=c.B,Prefix=p+'temporary.grant')['KeyCount'],'no pending grants')
        verified['terminal'][tag]=digest(enc(r))
    for k in ('pressure.json','objects.tsv'):
        p=c.base+'summary/'+rev+'/'+k
        b=Path(__file__).with_name(k).read_bytes()
        if not c.s.list_objects_v2(Bucket=c.B,Prefix=p)['KeyCount']:c.put(p,b)
        ensure(c.get(p)==b,'copy')
    data=enc(verified)
    p=c.base+'DELIVERY_'+digest(data)[:12]+'.json'
    if not c.s.list_objects_v2(Bucket=c.B,Prefix=p)['KeyCount']:c.put(p,data)
    ensure(c.get(p)==data,'delivery')
    print(p,digest(data))
if __name__=='__main__':main()
