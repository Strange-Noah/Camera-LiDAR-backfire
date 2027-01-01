from bind import *
from concurrent.futures import ThreadPoolExecutor
import zipfile,struct
from plan import TRACKS,CLOCK_TRACKS,REG
def main():
 x=json.loads(Path('tracks.json').read_bytes());reg=get_reg(s)
 r=json.loads(Path('raw.json').read_bytes())
 assert set(r)=={'72','83'} and set(x['tracks'])==set(map(str,TRACKS))
 for i,track in x['tracks'].items():
  a,refs=reg['inputs'][i];assert a==track and all(v==refs[k] for k,v in x['refs'][i].items())
  assert len(track['K'])==40 and all(len(m)==3 and len(m[0])==3 and m[2]==[0,0,1] for m in track['K'])
  assert len(set(track['track']['tokens']))==40 and track['track']['partition']=='train'
  assert all(v['bytes']>0 and len(v['sha256'])==64 for v in x['refs'][i].values())
 def exact(q):
  b=sub(q['ref'])
  assert len(b)%20==0 and len(b)>0
  return meta(b)
 with ThreadPoolExecutor(4)as pool:out=list(pool.map(exact,[q for row in r.values() for q in row]))
 print('raw',len(out),sum(v['bytes'] for v in out))
 for i in ('72','83'):
  z=zipfile.ZipFile(io.BytesIO(sub(x['refs'][i]['x0'])))
  for k in ['gt_loss','weights','delta','xyz','feature_id']:
   with z.open(k+'.npy')as f:print(i,k,f.read(122)[10:].strip()[:96])
 Path('verified-inputs.json').write_bytes(enc(dict(raw=out,tracks=meta(Path('tracks.json').read_bytes()),registration=REG)))
if __name__=='__main__':main()
