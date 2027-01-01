"""Create public data figures solely from the paired result tables."""
from pathlib import Path
import csv,html
P=Path('results')
def read(k,**kw):
 return [r for r in csv.DictReader((P/(k+'.csv')).open())if all(r[z]==v for z,v in kw.items())]
def fetch(k,**q):
 r,=read(k,area='pooled',**q)
 return r
groups=['original','0.5','5']
titles=['Original','0.5° start','5° start']
blue='#1B5A89';red='#C04E36';teal='#007C6D';dark='#142F40';gray='#546977';faint='#E2E9ED'
def rect(x,y,w,h,c):
 out.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{c}" rx="2"/>')
def label(x,y,s,n=15,c=dark,w=400,align='start'):
 out.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{n}" font-weight="{w}" text-anchor="{align}">{html.escape(str(s))}</text>')
def header(num,title,sub,h):
 global out
 out=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 {h}" width="1120" height="{h}" font-family="Arial, sans-serif"><title>{html.escape(title)}</title>']
 rect(0,0,1120,h,'#FFFFFF');rect(28,27,5,58,teal)
 label(49,47,'SGR   /   SCREEN 01     •     '+num,14,teal,700)
 label(48,82,title,28,dark,700);label(48,111,sub,16,gray)
def save(k):
 (P/(k+'.svg')).write_text('\n'.join(out+['</svg>'])+'\n')
def bar(x,y,n,scale,cc,fmt='.2f',gap=5):
 rect(x,y-12,max(0,n*scale),13,cc);label(round(x+n*scale+gap),y,format(n,fmt),14,cc,600)
header('01','Disagreement can amplify evidence on both sides','Wide-bank standard deviation · positive and negative contributions per point to nearest vs strongest wrong candidate',461)
for i,g in enumerate(groups):
 x=54+i*357;arr=read('deciles',area='pooled',group=g,method='wide1',contrast='deciles')
 label(x,155,titles[i]+'   /   '+arr[0]['frames']+' frames',18,dark,600)
 rect(x,276,290,1,gray)
 for r in arr:
  a=int(r['decile']);u=x+29*(a-1);pos=float(r['pos'])*46;neg=float(r['neg'])*46
  rect(u,276-pos,20,pos,teal);rect(u,277,20,neg,red);label(u+10,384,a,13,gray,500,'middle')
 label(x,411,'Top decile net  '+format(float(arr[-1]['net']),'+.3f'),15,dark,600)
label(54,441,'Low to high decile   •   Teal above zero favors the nearest rotation. Rust below zero favors the false peak.',15,gray)
save('01-deciles')
header('02','A wrong center can win on held-out directions','Strict F4 · mean bilateral wins out of 64 held-out pairs and error on the shared H bank',475)
for x,s in [(48,'Center'),(250,'Pairs at center'),(538,'Pairs at truth'),(822,'H error (°)')]:label(x,152,s,16,gray,600)
for j,k in enumerate(['G','0.01','0.5','2','5','blind_competitor','now','past']):
 r=fetch('center-summary',category=k,version='strict');y=188+j*35
 label(48,y,('blind'if k=='blind_competitor'else k)+f"   (n={r['n']})",16)
 for x,m,c,scale in [(250,'both',blue,3.4),(538,'at_G',teal,3.4),(822,'selected',red,37)]:bar(x,y,float(r[m]),scale,c)
label(48,461,'Axis offsets are in degrees. Six directions share one anchor per track. Blind centers were selected without truth.',14,gray)
save('02-oracle')
header('03','Adopting a reference vs using it to reweight points','Closed-loop time-averaged error (°) · 12 paired events per start · lower is better',417)
for i,g in enumerate(groups):
 x=42+i*362;label(x,158,titles[i],18,dark,600)
 for j,(k,l) in enumerate([('current_direct','Now'),('current','Now + weights'),('past_direct','Past'),('past','Past + weights')]):
  row=fetch('arms',group=g,arm=k);y=202+j*42
  label(x,y,l,14);bar(x+111,y,float(row['A']),23,teal if 'direct'in k else blue)
 v=fetch('pairs',group=g,arm='past_direct',ref='current_direct')
 label(x,377,'Past wins '+v['A_lower']+'/12 vs now, direct',15,gray,600)
save('03-reference')
header('04','History helps ranking even when false peaks persist','Fixed H · first frames excluded · 468 states per start · mean rotation error in degrees',460)
for i,g in enumerate(groups):
 x=46+i*359;label(x,158,titles[i],18,dark,600)
 for j,(a,label_) in enumerate([('mean','One frame'),('mean','Mean'),('median','Median'),('rank','Rank'),('medoid','Medoid')]):
  v=fetch('windows',group=g,window='nonfirst',method=a)
  y=201+36*j
  label(x,y,label_,15);bar(x+87,y,float(v['error' if j else 'all']),40,teal if j else blue)
 label(x,387,f"Wrong peak repeat   {float(v['repeat']):.1%}",15,red,600)
 label(x,413,f"Neighbor rank correlation   {float(v['corr']):.3f}",15,gray)
label(46,445,'History uses up to five observations including the current frame. Repeat uses a 1° neighborhood.',14,gray)
save('04-window')
header('05','Recovery, preservation and online availability are different outcomes','Success counts out of 12 events per column · actual online P95 in ms on two separate, isolated tracks',747)
for x,s in [(48,'Arm'),(230,'Original · stable'),(453,'0.5° · active safe'),(683,'5° · stable'),(884,'Cold P95 / valid of 80')]:label(x,152,s,16,gray,600)
for j,a in enumerate(['all','random','d1','d2','d3','d4','self','cross','current_direct','past_direct','current','past','mean','median','rank','medoid']):
 y=190+32*j;label(48,y,a,16,dark,500)
 for i,g in enumerate(groups):
  x=[230,453,683][i];r=fetch('arms',group=g,arm=a)
  v=int(r['active' if i==1 else 'stable'])
  rect(x,y-12,144,13,faint);rect(x,y-12,v*12,13,teal if i==1 else blue);label(x+153,y,v,15,dark,600)
 if a in ['all','d1','cross','mean']:
  v=fetch('arms',group='clock',arm=a);ms=float(v['p95'])*1000
  label(889,y,f"{ms:.1f} ms   /   {v['fresh']}",16,red if ms>174.775165 else dark,600)
 else:label(889,y,'—',14,gray)
label(48,718,'Active safe requires an unbroken ≤1° record and at least five fresh decisions. Blank timing entries were outside the pilot.',15,gray)
save('05-closed')
