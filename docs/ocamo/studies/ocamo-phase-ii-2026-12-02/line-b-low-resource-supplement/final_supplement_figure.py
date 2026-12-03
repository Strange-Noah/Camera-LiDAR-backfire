"""Render resource curves with the source boundary shown by dashed segments."""
import json,math,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
source,out=map(Path,sys.argv[1:3])
summary=json.loads(source.read_bytes())
im=Image.new("RGB",(1750,620),"white")
d=ImageDraw.Draw(im)
font=ImageFont.load_default(size=19)
title=ImageFont.load_default(size=29)
subtitle=ImageFont.load_default(size=20)
arms=['SchaulFixed','Schaul','BOBYQA','AnalyticalTrust']
names=['Fixed SGDSchaul','Adaptive SGDSchaul','BOBYQA','Analytical Trust']
colors=['#555e68','#216db4','#11774c','#a14007']
ratios=['alpha-0.01','alpha-0.02','alpha-0.05','alpha-0.1','alpha-0.25','alpha-0.5','alpha-1']
labels=['1%','2%','5%','10%','25%','50%','100%','23.166 ms']
slots=ratios+['original-matched']
metrics=[('Stable recovery at 0.5°',0,100,lambda r:100*r['recovery']['0.5']['count']/108),
         ('Restricted mean recovery (s)',0,20,lambda r:r['recovery']['0.5']['restricted_mean_s']),
         ('Final SO(3) median (°), log scale',-3,1,lambda r:math.log10(r['final_so3_deg'][0]))]
d.text((49,25),"Historical Test · Line B compute budgets",font=title,fill='#0b2039')
d.text((49,65),"108 trajectories per condition · CPU3M · fixed wall slot shown at right",font=subtitle,fill='#465265')
series={k:{r['slot']:r for r in summary['groups'] if r['split']=='test' and r['arm']=='current--'+k} for k in arms}
for panel,(name,low,high,metric) in enumerate(metrics):
 x0=75+panel*565; y0=130; width=466; height=350
 d.text((x0,y0-27),name,font=subtitle,fill='#152940')
 for j in range(5):
  v=low+(high-low)*j/4; y=round(y0+height*(1-j/4))
  d.line((x0,y,x0+width,y),fill='#dde3e8',width=2)
  tick=f'{10**v:g}' if panel==2 else f'{v:g}'
  d.text((x0-6,y),tick,font=font,fill='#526170',anchor='rm')
 sep=x0+width/7*6.5
 d.line((sep,y0,sep,y0+height),fill='#c2cbd6',width=2)
 xs=[x0+width/7*i for i in range(8)]
 for px,label in zip(xs,labels):
  d.text((px,y0+height+16),label,font=font,fill='#526170',anchor='mt')
 for arm,c in zip(arms,colors):
  rows=series[arm]; points=[]
  for i,slot in enumerate(slots):
   r=rows[slot]; py=y0+height*(1-(metric(r)-low)/(high-low))
   points.append((xs[i],py,r['source']))
  for (x1,y1,s1),(x2,y2,s2) in zip(points[:6],points[1:7]):
   if s1==s2:
    d.line((x1,y1,x2,y2),fill=c,width=3)
   else:
    for n in (0,2,4,6):
     d.line((x1+(x2-x1)*n/8,y1+(y2-y1)*n/8,x1+(x2-x1)*(n+1)/8,y1+(y2-y1)*(n+1)/8),fill=c,width=3)
  for x,y,s in points:
   d.ellipse((x-5,y-5,x+5,y+5),fill='white' if s!='supplement' else c,outline=c,width=2)
for i,(name,c) in enumerate(zip(names,colors)):
 x=78+320*i; y=552
 d.line((x,y+10,x+25,y+10),fill=c,width=3); d.text((x+34,y),name,font=font,fill='#152940')
d.text((78,587),"Open markers denote reused high-share CPU3M runs. The fixed wall slot is a separate budget condition.",font=font,fill='#526170')
im.save(out)
