from learn import *
import json,gzip,hashlib,os
from pathlib import Path
from types import SimpleNamespace as NS
from run import replay
from core import *
def generate(seed):
 return ['legacy','F1','F2','F3','F4','visibleIntersect','visibleFill','rolling','D1','D2','D3','D4'] if seed==20261127 else ['F2','D2','D3','D4']
def export(net):
 return {k:v.detach().tolist() for k,v in net.state_dict().items()}
def decode(name,state,seed):
 net=Net(name,seed)
 net.load_state_dict({k:torch.tensor(v) for k,v in state.items()});return net.eval()
def pilot(data):
 net=Net('F2',20261127);opt=torch.optim.AdamW(net.parameters(),lr=.001)
 stats=[]
 for i in range(24):
  opt.zero_grad()
  loss,info=frame(net,data[0][0]);loss.backward()
  stats.append([loss.item(),float(nn.utils.clip_grad_norm_(net.parameters(),float('inf'),error_if_nonfinite=True)),info['sd']])
  opt.step()
 torch.testing.assert_close(next(net.parameters()),next(decode('F2',export(net),20261127).parameters()),rtol=0,atol=0)
 x=torch.tensor(data[0][0][1][:,cols('F2')])
 assert torch.equal(net(x),decode('F2',export(net),20261127)(x))
 assert stats[-1][0]<stats[0][0] and stats[-1][2]>0
 return stats
def execute(job,paths,publish):
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 tm=time.monotonic();data=[]
 for i in range(84):
  with open(paths['t'+str(i)],'rb') as fp:d=pickle.load(fp)
  assert len(d)==40 and all(len(v[0])==len(v[5]) for v in d);data.append(d)
 out=dict(i=0,cases=[],stage='fit',key=job['key'],pilot=pilot(data),fits={},checks={},models={})
 for seed in [20261127,20261128,20261129]:
  for name in generate(seed):
   token=name+'_'+str(seed)
   def save(epoch,b):out['checks'][token+'_'+str(epoch)]=publish(token+'_'+str(epoch),b)
   m,which,h=train(data,name,seed,save)
   net=Net(name,seed);net.load_state_dict(m)
   out['models'][token]=export(net)
   out['fits'][token]=dict(best=which,parameters=sum(p.numel() for p in net.parameters()),seconds=sum(q['seconds'] for q in h),loss=[[np.mean(q['train']),np.mean(q['holdout'])] for q in h])
   print('fitted',token,which,flush=True)
 out['elapsed']=time.monotonic()-tm
 return out
def head_fit(job,paths,publish):
 tm=time.monotonic();data=[]
 for i in range(84):
  with open(paths['t'+str(i)],'rb') as fp:data.append(pickle.load(fp))
 gate=job['gate'];seed=20261127
 out=dict(i=0,cases=[],stage='head',key=job['key'],checks={},models={},gate=gate)
 def save(epoch,b):
  token='head_'+str(epoch);out['checks'][token]=publish(token,b)
 best,epoch,h=train(data,gate,seed,save,decode(gate,job['model'],seed).state_dict())
 out.update(epoch=epoch,head={k:v.tolist() for k,v in best.items()},elapsed=time.monotonic()-tm)
 return out
