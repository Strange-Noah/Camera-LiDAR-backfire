import pandas as pd
from pathlib import Path
p=Path('closure16')
s=pd.read_csv(p/'summary.csv')
s=s[(s.clock=='B_O')&(s.p==1)].sort_values('model')
parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 460" width="1020" height="460" role="img"><title>Full visible support at 174.775 ms on one CPU worker</title><rect width="1020" height="460" fill="#f6f8fa"/>']
def label(x,y,t,size=15,color='#203348',weight=400):
 parts.append(f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}">{t}</text>')
def bar(x,y,w,color,h=12):
 parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{color}"/>')
label(30,38,'Confirmation improves in some cases. Retention remains rare.',25,weight=700)
label(30,65,'Validation   /   full visible pool   /   native P95 budget 174.775 ms   /   AMD EPYC 7B12',16)
for x,t in [(30,'Model'),(205,'Confirmed / held (%)'),(576,'Capped time (s)'),(760,'Setup (ms)'),(895,'Final (deg)')]:label(x,104,t,15,weight=700)
for i,(_,r) in enumerate(s.iterrows()):
 y=136+42*i
 label(30,y,r.model+'  '+['Point','Global','Regional','Agreement','Complement','Regional + EMA'][i])
 bar(205,y-13,240,'#dfe7ee');bar(205,y-13,240*r.confirm,'#1d6694');bar(205,y+1,240*r.held,'#00836a',6)
 label(463,y,'%.1f / %.1f'%(100*r.confirm,100*r.held))
 label(595,y,'%.2f'%r.confirmation)
 label(777,y,'%.2f'%r.S_ms)
 label(915,y,'%.2f'%r.final)
bar(30,385,18,'#1d6694');label(55,396,'Five fresh estimates within 1 degree')
bar(385,385,18,'#00836a');label(410,396,'No later fresh estimate outside 1 degree')
label(30,433,'Each track counts once. C5 averages three repeats per track. Setup is conditional on reaching selection.',14)
(p/'context.svg').write_text('\n'.join(parts+['</svg>']))
