from inspectresults import *
rows=[]
for n in ('gate','mech','u','ow','ou','q'):
 t=loadcsv(n+'_tracks')
 for (key,cpu),z in by([r for r in t if r['R']!=None],lambda x:(x['key'],x['cpu'])).items():
  rows.append(dict(key=key,cpu=cpu,n=len(z),R=tot(z,'R'),H=tot(z,'H'),E=avg(z,'E'),ms=avg(z,'ms') if z[0].get('ms')!=None else None))
save('hardware',rows)
mapcpu={x['i']:x['cpu'] for x in loadcsv('gate_tracks')}
z=loadcsv('gate_frames')
r=[]
for (cpu,p,b),x in by(z,lambda r:(mapcpu[r['i']],r['name'].split('/')[2],r['slot_allowance'])).items():
 pre=[sum(v[k] for k in ('descriptor_s','forward_s','select_s','compact_s')) for v in x if v['descriptor_s']]
 m=dict(cpu=cpu,p=p,b=b,n=len(x),prefix_ms=median(pre)*1000,cost_ms=median(v['objective_wall_s']/v['loss_calls']*1000 for v in x if v['loss_calls']),**{k:med(x,k)*1000 for k in ('select_s','descriptor_s','compact_s','forward_s','wall_s','output_latency')})
 print(cpu[:3],p,b,*[round(m[k],3) for k in ('prefix_ms','select_s','cost_ms')]);r.append(m)
save('clock',r)
for p in [0.025,0.05]:
 d=[v for v in loadcsv('mech_tracks') if v['key']==f'U5/{p}/hybrid/1']
 b=[v for v in loadcsv('u_tracks') if v['key']==f'U/{p}/T2_A0']
 for a in d:
  m=next(v for v in b if v['i']==a['i'])
  print(p,int(a['i']),a['cpu'][:3],m['cpu'][:3],round(a['ms'],2),round(m['ms'],2))
