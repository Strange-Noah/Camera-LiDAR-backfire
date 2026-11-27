"""Vector SVG companion to the Figure-1 adaptation, using identical frozen tables/scales."""
from pathlib import Path
import csv,html,hashlib,json
r=Path(__file__).resolve().parent
D=list(csv.DictReader((r/'underlying-paired-table.csv').open()))
A=list(csv.DictReader((r/'underlying-five-seed-summary.csv').open()))
ink='#202C3A';muted='#52616F';blue='#0072B2';orange='#D55E00'
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900" role="img" aria-labelledby="title desc">',
'<title id="title">Online Calibration Improves Alignment but Does Not Fully Restore Fusion Performance</title>',
'<desc id="desc">Figure 1 adaptation. Left: mAP means with seed standard deviations. Right: 25 paired mAP differences in percentage points, with five-seed means and zero reference.</desc>',
'<rect width="1600" height="900" fill="white"/>','<g font-family="Arial, Helvetica, sans-serif">']
def text(x,y,t,size=16,color=ink,anchor='start',weight='normal',extra=''):
 s.append(f'<text x="{x:.3f}" y="{y:.3f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{html.escape(t)}</text>')
def line(x1,y1,x2,y2,c,w=1,dash='',opacity=1):
 s.append(f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}" opacity="{opacity}"/>')
def dot(x,y,c,rad=5,opacity=1):s.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{rad}" fill="{c}" opacity="{opacity}"/>')
def diamond(x,y):s.append(f'<path d="M{x:.3f},{y-6:.3f} l6,6 l-6,6 l-6,-6 Z" fill="{ink}"/>')
text(800,52,'Online Calibration Improves Alignment',33.3,anchor='middle',weight='bold')
text(800,95,'but Does Not Fully Restore Fusion Performance',33.3,anchor='middle',weight='bold')
text(800,137,'25 paired conditions  |  5 noise levels × 5 seeds  |  6,019 validation frames per condition  |  Preselection OFF',16,muted,'middle')
text(115,188,'A  Detection performance',22.2,weight='bold')
text(115,213,'Five-seed means; error bars show ±1 seed SD',14.6,muted)
text(890,188,'B  Paired detection recovery',22.2,weight='bold')
text(890,213,'Overall mean: +0.1845 pp  ·  dashed line across all 25 pairs',14.6,muted)
xA=lambda x:115+(x-.75)/4.5*675
xB=lambda x:890+(x-.75)/4.5*635
yA=lambda y:540-(y-62.5)/6.55*303
yB=lambda y:540-(y+.025)/.43*303
for y in range(63,70):
 line(115,yA(y),790,yA(y),'#E5E9ED',1);text(105,yA(y)+5,str(y),16,muted,'end')
for y in [0,.1,.2,.3,.4]:
 line(890,yB(y),1525,yB(y),'#E5E9ED',1);text(880,yB(y)+5,f'{y:.1f}',16,muted,'end')
for f,col,dash in [('clean_mAP','#374151','16 8'),('lidar_mAP','#7B8490','2 7')]:line(115,yA(100*float(D[0][f])),790,yA(100*float(D[0][f])),col,2.3,dash)
for key,c in [('perturbed',blue),('corrected',orange)]:
 pts=[]
 for row in A:
  x=xA(float(row['sigma']));y=100*float(row[key+'_mAP_mean']);sd=100*float(row[key+'_mAP_sd']);pts.append((x,yA(y)))
  line(x,yA(y-sd),x,yA(y+sd),c,1.5,opacity=.75)
  for end in [y-sd,y+sd]:line(x-7.5,yA(end),x+7.5,yA(end),c,1.5,opacity=.75)
 s.append('<polyline points="'+' '.join(f'{x:.3f},{y:.3f}' for x,y in pts)+f'" fill="none" stroke="{c}" stroke-width="2.5"/>')
 for x,y in pts:dot(x,y,c,5.5)
line(890,yB(0),1525,yB(0),'#586573',2)
mean=sum(float(d['delta_mAP_pp']) for d in D)/25
line(890,yB(mean),1525,yB(mean),orange,1.9,'14 7',.7)
for d in D:dot(xB(float(d['plot_sigma'])),yB(float(d['delta_mAP_pp'])),orange,4.8,.62)
for a in A:diamond(xB(float(a['sigma'])),yB(100*float(a['delta_mAP_mean'])))
for i in range(1,6):
 text(xA(i),565,str(i),16,muted,'middle');text(xB(i),565,str(i),16,muted,'middle')
text(452.5,595,'Rotational noise σ (° per axis)',17,anchor='middle')
text(1207.5,595,'Rotational noise σ (° per axis)',17,anchor='middle')
text(64,388,'mAP (%)',17,anchor='middle',extra='transform="rotate(-90 64 388)"')
text(842,388,'ΔmAP: Corrected − Perturbed (pp)',17,anchor='middle',extra='transform="rotate(-90 842 388)"')
line(220,645,240,645,'#374151',2.3,'16 8');text(250,651,'Clean',15)
line(470,645,490,645,'#7B8490',2.3,'2 7');text(500,651,'LiDAR-only',15)
line(220,675,240,675,blue,2.3);dot(230,675,blue,4);text(250,681,'Original Perturbed Fusion',15)
line(470,675,490,675,orange,2.3);dot(480,675,orange,4);text(500,681,'OCaMo-Corrected Fusion',15)
dot(1090,660,orange,4.8,.62);text(1110,666,'Individual seed',15)
diamond(1280,660);text(1300,666,'Five-seed mean',15)
s.append('<rect x="48" y="722.25" width="1504" height="94.5" rx="8" fill="#F2F5F7"/>')
for x in [540.8,1040]:line(x,739,x,799,'#D8E0E6',1)
for x,value,label,size in [(288,'76.6%','of camera trajectories reduced rotational error',28),(790.4,'+0.1112 pp','mean NDS difference',28),(1299.2,'σ = 4° and 5°: below LiDAR-only','Corrected five-seed means, for both mAP and NDS',20)]:
 text(x,760,value,size,anchor='middle',weight='bold');text(x,794,label,14.3,muted,'middle')
text(48,846,'Method: Corrected uses B64; historical references use the original inference path. Strict prediction identity failed despite accepted geometry/sample alignment.',12.5,muted)
text(48,868,'Historical numerical differences limit attribution of small detection gains to calibration. SD denotes seed variability, not a confidence interval. pp = percentage points.',12.5,muted)
s+=['</g>','</svg>'];(r/'OCaMo_BEVFusion_Spatial_Recovery.svg').write_text('\n'.join(s)+'\n')
source=r.parent/'cpu-final-capacity-2026-11-18/recovered/outputs/figures'
receipt={'adapted_from':'Existing Figure 1 mAP/NDS figure: reuse mAP panel; replace NDS panel with paired differences from its existing detection table','new_experiments':False,'paid_compute':False,'publishing':False,'seed_count':5,'condition_count':25,'overall_delta_mAP_pp':mean,'overall_delta_NDS_pp':sum(float(d['delta_NDS_pp']) for d in D)/25,'panel_A_mAP_percent_limits':[62.5,69.05],'panel_B_delta_mAP_pp_limits':[-.025,.405],'uncertainty':'Sample SD across five seeds, not confidence intervals','seed_display_offsets':'Fixed -0.15,-0.075,0,+0.075,+0.15 degrees for visibility only','sources':{n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in ['paired-detection.csv','five-seed-detection.csv']},'formats':'PNG 3840×2160; native vector SVG 1600×900 (same content/scales; device text metrics may differ).','renderers':'Existing R ggplot2/patchwork + native Quartz PNG; standard-library SVG companion, no dependencies installed.'}
(r/'figure-provenance.json').write_text(json.dumps(receipt,indent=2)+'\n')
