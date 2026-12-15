from inspectresults import *
def census():
 d=loadcsv('u_frames')
 assert len(d)==1920 and len({(x['i'],x['j'],x['p']) for x in d})==1920
 for k,x in by(d,lambda r:r['p']).items():
  n=sum(round(v['recall']*v['K']) for v in x)
  print('pool',k,n,tot(x,'K'),tot(x,'V'),tot(x,'N'),avg([dict(z=v['recall']*min(1,v['K']/v['V'])) for v in x],'z'),sum(r['sameA'] for r in x),sum(r['sameB'] for r in x),max(r['vis'] for r in x))
  print([(j,round(avg(t,'recall'),3)) for j,t in by(x,lambda v:v['i']//6).items()])
 rows=loadcsv('u_tracks');print('obs',len(rows),sum(r.get('missing')==1 for r in rows))
 for r in loadcsv('paired'):
  if r['A'].endswith(('T2_C0','D0.1','D0.5','D0.9','T2_B0')):print(r['A'],r['cpu_n'],r['NI'],*[round(r[f],3) for f in ('E95','Ecpu','Escenemin','Escenemax','Etrackmin','Etrackmax','Eno8')])
 for n in ['U/0.025/T2_A0','U/0.05/T2_B0','U/0.05/T2_C0']:
  print(n,[(v['i'],v['E'],v['R'],v['H']) for v in rows if v['i']==8 and v['key']==n])
 for x in load('prior.json')['paired']:
  a,b=x['left'];m=next(r for r in loadcsv('paired') if r['A'].startswith(('q/' if a=='Q3' else 'ou/')+b+'/') and abs(float(r['A'].split('/')[-1])-x['slot'])<1e-8)
  assert all(abs(m[k]-v)<1e-7 for k,v in zip(['R95','H95','E95'],x['upper']))
 print('six paired checks OK')
if __name__=='__main__':census()
