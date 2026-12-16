from pathlib import Path
import pandas as pd
d=Path('review16');s=pd.read_csv(d/'curves.csv');v=pd.read_csv(d/'traces.csv')
bud=sorted(s.clock.unique());assert len(bud)==6
f=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 503"><rect width="1080" height="503" fill="#fafbf8"/><g font-family="Arial,sans-serif" fill="#142c36">']
def txt(x,y,t,sz=15,a='start',color='#142c36'):
 f.append(f'<text x="{x}" y="{y}" font-size="{sz}" text-anchor="{a}" fill="{color}">{t}</text>')
txt(38,42,'SGR  /  Validation     •     Processing budget and recovery',26)
txt(38,73,'24 tracks × 3 repeats per setting. Points show observed budgets only. No interpolation.',16)
for o,col,k in [('cold_edges','#ae4217',0),('tree_ready','#006969',1)]:
 txt(38+410*k,106,['●  Edge coordinates available, build tree','●  Tree already available'][k],16,color=col)
for n,title in enumerate(['Best confirmation rate','Best retention rate','Mean fresh output coverage']):
 x=42+n*349;txt(x,150,title,18)
 for h in [0,25,50,75,100]:
  y=403-2.24*h;txt(x+25,y+4,str(h),12,'end')
  f.append(f'<path stroke="#ccd7d7" d="M{x+30} {y}h267"/>')
 for j,b in enumerate(bud):
  xx=x+42+47*j;txt(xx,427,'23.17' if j==4 else str(int(b)),12,'middle')
  for k,(o,col) in enumerate([('cold_edges','#ae4217'),('tree_ready','#006969')]):
   rows=s[(s.clock==b)&(s.origin==o)]
   pct=100*([rows.mean_confirmed_of_24.max()/24,rows.mean_retained_of_24.max()/24,v[(v.clock==b)&(v.origin==o)].pub.mean()][n])
   f.append(f'<circle cx="{xx-4+8*k}" cy="{403-2.24*pct}" r="4" fill="{col}"/>')
 txt(x+160,450,'Budget (ms)',14,'middle')
txt(38,485,'Rates in %. The best confirmation and retention values may come from different configurations. Development CPUs only.',15)
(d/'budget.svg').write_text(''.join(f)+'</g></svg>')
