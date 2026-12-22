"""Plain SVG from independently reconstructed Validation tables."""
from pathlib import Path
import pandas as pd
import xml.etree.ElementTree as ET
P=Path(__file__).resolve().parent
def table(f):return pd.read_csv(P/(f+'.csv'))
v=table('main').query("split=='validation'").set_index(['arm','band'])
t=table('clock_range').query("band=='original'").set_index('arm')
assert t.cpu.nunique()==1
arms=['O','C2-Open','C0-A0','C0-A1','C0-A2','C0-A3','C2-A0','C2-A1','C2-A2','C2-A3','B1','B2','C-N']
ink='#183347';blue='#226793';teal='#007a6c';gray='#506779';amber='#b84f24'
def label(x,y,s,size=15,color=ink,bold=400):
 g.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" fill="{color}">{s}</text>')
def bar(x,y,w,color,h=10):
 g.append(f'<rect x="{x}" y="{y-h}" width="{w:.3f}" height="{h}" rx="3" fill="{color}"/>')
def title(name,sub):
 g.clear();g.extend(['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="700" viewBox="0 0 1000 700" font-family="Arial, sans-serif">','<rect width="100%" height="100%" fill="white"/>'])
 label(24,33,'ABC-v1.1    /    VALIDATION    +    24 TRACKS',14,teal,700)
 label(24,70,name,27,ink,700);label(24,98,sub,16,gray)
def row(i,a):
 y=174+37*i
 if i%2==0:bar(16,y+12,964,'#f2f6f9',36)
 label(25,y,a,16,ink,600)
 return y
def write(name):
 s='\n'.join(g+['</svg>']);ET.fromstring(s);(P/(name+'.svg')).write_text(s+'\n')
g=[]
title('Stable recovery and active preservation','Controlled starts. Each bar has a 0–100% scale. KEEP counts as fresh even when the pose does not change.')
for x,k in zip([142,415,696],['5°    Stable recovery','0.5°    Active preservation','0°    Active preservation']):label(x,133,k,16,ink,700)
for i,a in enumerate(arms):
 y=row(i,a)
 for x,b in zip([142,415,696],['five','half','zero']):
  z=v.loc[(a,b),'stable' if b=='five' else 'active']
  bar(x,y,183,'#dbe5ea');bar(x,y,183*z,blue if b=='five' else teal)
  label(x+194,y,f'{z:.1%}')
label(25,662,'Equal weight within each start for repeats and training seeds, then within track for directions.',15,gray)
label(25,684,'Offline Hold omitted. Six directions per nonzero controlled radius. Development evidence only.',15,gray)
write('stability')
title('Terminal error and end-to-end time','Original starts. Intel Xeon 2.20 GHz only. Timing range spans per-repeat, per-seed frame P95 values.')
label(145,132,'Mean terminal error (°)   /   lower is better',16,ink,700)
label(555,132,'Frame P95 (ms)   /   min to max',16,ink,700)
for i,a in enumerate(arms):
 y=row(i,a);z=v.loc[(a,'original'),'E'];lo=t.loc[a,'p95_low'];hi=t.loc[a,'p95_high']
 bar(145,y,z*35,blue);label(445,y,f'{z:.3f}')
 bar(555+(lo-155)*1.76,y,max((hi-lo)*1.76,1),teal);label(835,y,f'{lo:.1f}–{hi:.1f}')
bar(555+(174.775165-155)*1.76,632,2,amber,487)
label(25,662,'Orange line at 174.775165 ms. Native O ran without a deadline. No online arm had zero overruns.',15,amber)
label(25,684,'All 24 tracks contribute to error. C-N produced no fresh estimate. Offline Hold has no measured clock.',15,gray)
write('accuracy_clock')
