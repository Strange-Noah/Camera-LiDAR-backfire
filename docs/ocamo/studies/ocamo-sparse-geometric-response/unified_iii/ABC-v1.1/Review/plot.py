"""Draw the original far-start outcomes. Each bar uses the full eligible population."""
import csv
from pathlib import Path
from xml.etree import ElementTree as ET
p=Path(__file__).resolve().parent
with open(p/'outcomes_by_start.csv') as f:
    records={r['arm']:r for r in csv.DictReader(f) if r['split']=='validation' and r['layer']=='original_far'}
g=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 574" width="1000" height="574" font-family="Arial, sans-serif">','<title>ABC-v1.1 • First confirmation and subsequent loss of calibration</title>']
def box(x,y,w,h,c):
    g.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def label(x,y,t,size=15,bold=400,c='#112f43',pos='start'):
    g.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{bold}" text-anchor="{pos}">{t}</text>')
navy='#112f43';muted='#496276';teal='#087a70';rust='#c45927'
box(0,0,1000,574,'#fff');label(26,32,'ABC-v1.1    /    ORIGINAL STARTS    /    20 TRACKS ABOVE 1°',14,700,muted)
label(26,71,'What happened after the first five good outputs?',30,700)
for x,c,t in [(26,teal,'Stayed within 1°'),(227,rust,'Exceeded 1° later')]:
    box(x,95,16,14,c);label(x+24,108,t)
label(963,108,'Bars show first confirmations as % of all eligible runs',15,400,muted,'end')
for x,t in [(657,'Confirmed'),(798,'Later exit'),(952,'Final stable')]:label(x,151,t,15,700,navy,'end')
for j in range(5):
    x=144+j*107;box(x,161,1,308,'#dce4ea');label(x,151,str(j*10)+'%',13,400,muted,'middle')
for i,a in enumerate(['C2-Open','C2-A0','C2-A1','C2-A2','C2-A3','B1','B2']):
    d=records[a];n=int(d['n']);y=191+i*43
    c,h,l,s=[float(d[k])*100/n for k in ('confirm','held','lost_after_confirm','success')]
    assert abs(c-h-l)<1e-8
    label(26,y,a,17,700);box(144,y-16,h*10.7,20,teal);box(144+h*10.7,y-16,l*10.7,20,rust)
    for x,z,col in [(657,c,navy),(798,l,rust),(952,s,teal)]:label(x,y,f'{z:.1f}%',17,700,col,'end')
box(26,485,948,1,'#c3d4dc')
label(26,515,'Final stability is scored separately. A later recovery can qualify, and a late first confirmation may lack follow-up.',15,400,muted)
label(26,543,'Five clock repeats per track. B1 and B2 also average five training seeds. Repeats do not add independent tracks.',15,400,muted)
g.append('</svg>');s='\n'.join(g);ET.fromstring(s);(p/'confirmation.svg').write_text(s+'\n')
