from cloud import *
def prepare():
 files={};data={}
 for key in ['directions','v1_response_scales','oracle_design']:
  name=key+'.json';b=Path(name).read_bytes()
  data[key]=json.loads(b)
  files[name]=dict(path='docs/ocamo/studies/ocamo-phase-iv-ceiling-attribution/execution/frozen/Phase_II/phase_ii/protocol/'+name,revision=REV,**meta(b))
 a=data['directions']['A'];sc=data['v1_response_scales']
 assert len(a)==26 and all(u==[-x for x in v]for u,v in zip(a[::2],a[1::2]))
 assert all(abs(sum(z*z for z in v)-1)<1e-12 for v in a)
 assert sc['construction_deg']==[.01,.1,.5] and 'right-multiplicative'in data['oracle_design']['coordinate']
 src=dict(sources=files,registration=json.loads(Path('tracks.json').read_bytes())['registration'],matched='execution/e3_t_matched_f4_worker.py',rev=REV)
 Path('cal-source.json').write_bytes(enc(src))
 b=enc(dict(directions=a[::2],s_a=sc['s_a'],s_c=sc['s_c'],source_sha256=sha(enc(src))))
 Path('cal.json').write_bytes(b)
 print('cal',sha(b))
if __name__=='__main__':prepare()
