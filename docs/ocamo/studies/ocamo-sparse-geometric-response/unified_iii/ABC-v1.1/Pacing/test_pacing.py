"""Dry replay of the entire remaining registered matrix. No push or real grant."""
import paced as p, tempfile, copy
from unittest.mock import patch
from pathlib import Path
def test():
 actual,live,history=p.states()
 jobs=p.graph(); full=['controlled/'+str(i) for i in jobs['controlled']['parts']]
 first=full[:492]; assert all(i in actual for i in first)
 rec={k:v for k,v in actual.items() if not k.startswith('controlled/') and not k.startswith('summary/')}
 rec.update({k:actual[k] for k in first})
 act={'controlled-0202':{'stage':'controlled','keymap':{k.split('/')[1]:'active' for k in full[492:498]}}}
 old={};sent=[];clock=[10000.]
 def tick():return clock[0]
 def submit(stage,items,label):
  assert stage=='controlled' and len(act)<2
  assert not sent or tick()-sent[-1][0]>=1800
  parts=[q[0]['index'] for q in items]
  assert len({tuple(z.split('_')[1:]) for z in parts})==1
  assert all('controlled/'+z not in rec and not any(z in d['keymap'] for d in act.values()) for z in parts)
  assert len(parts)==len(set(parts))
  sent.append((tick(),parts))
  act[label]=dict(stage=stage,keymap=dict.fromkeys(parts,'mock'))
  sub=p.D/label;sub.mkdir();(sub/'receipt').touch();p.dump(sub/'push',dict(time=tick()))
 def finish(k):
  b=act.pop(k);old[k]=dict(stage='controlled',failed=[],status='COMPLETE')
  for q in b['keymap']:rec['controlled/'+q]=dict(proof={'elapsed':200.})
 with tempfile.TemporaryDirectory() as d,patch.object(p,'D',Path(d)),patch.object(p,'states',lambda:(rec,act,old)),patch.object(p,'collect',lambda *a:False),patch.object(p,'send',submit),patch.object(p,'report',lambda *a:None),patch.object(p,'item',lambda s,i,r:({'index':i},{})),patch.object(p.time,'time',tick),patch.object(p,'window',lambda h,n:2):
  for s in jobs:(p.D/('stage_'+s)).touch()
  f=p.D/'controlled-0202';f.mkdir();(f/'receipt').touch()
  assert p.advance() and not sent
  p.dump(f/'push',dict(time=clock[0]-1200))
  assert p.advance() and not sent
  finish('controlled-0202');clock[0]+=599
  assert p.advance() and not sent
  clock[0]+=1
  assert p.advance() and len(sent)==1 and len(sent[0][1])==6
  finish(next(iter(act)))
  for phase in range(18):
   clock[0]+=1800
   assert p.advance() and len(act)==1 and len(sent[-1][1])==16
   clock[0]+=1799
   assert p.advance() and len(act)==1
   clock[0]+=1
   assert p.advance() and len(act)==2 and len(sent[-1][1])==8
   finish(list(act)[1]);clock[0]+=1800
   assert p.advance() and len(act)==1
   finish(next(iter(act)))
  assert len(sent)==37 and ['controlled/'+z for _,batch in sent for z in batch]==full[498:]
  assert p.controlled_size(24,1)==24 and p.controlled_size(6,2)==6
 print('PASS 438 pending keys, 37 submissions, 18 paired phases, cooldown, reservations, reverse completion, no duplicates')
if __name__=='__main__':test()
