"""Generate the review figure from the published frame errors. No plotting packages."""
import math, json
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET
from analyze import ROT, check
root=Path(__file__).resolve().parent
rows=json.loads((root/'paired.json').read_bytes())
check(rows)
def series(c,mode):
    tracks=[[x['initial']]+x[mode]['frame_deg'] for x in rows if x['view']==c]
    return [median(v) for v in zip(*tracks)]
curves={(c,m):series(c,m) for c in ROT for m in ('original','virtual')}
low=min(min(x) for x in curves.values())
assert low>0
lower=min(-1,math.floor(math.log10(low)))
upper=math.log10(200)
dark,grey,orig,virt='#132b3a','#506375','#bd5016','#006b82'
svg=ET.Element('svg',dict(xmlns='http://www.w3.org/2000/svg',viewBox='0 0 1110 670',width='1110',height='670'))
ET.SubElement(svg,'title').text='PF-v1.4 | Framewise median SO(3) error, paired development replay'
def element(tag,**kwargs):return ET.SubElement(svg,tag,{k.replace('_','-'):str(v) for k,v in kwargs.items()})
def txt(x,y,v,size=14,color=grey,bold=400,align='start'):
    element('text',x=x,y=y,fill=color,font_family='Arial, Helvetica, sans-serif',font_size=size,font_weight=bold,text_anchor=align).text=v
def line(x0,y0,x1,y1,color,width=1,dash='none'):
    element('line',x1=x0,y1=y0,x2=x1,y2=y1,stroke=color,stroke_width=width,stroke_dasharray=dash)
element('rect',x=0,y=0,width=1110,height=670,fill='white')
txt(32,38,'Rotation error over 40 frames',26,dark,700)
txt(32,64,'Median across eight paired tracks per view  /  degrees, logarithmic scale',16)
for i,(label,col,dash) in enumerate([('Original',orig,'6 4'),('Virtual LiDAR',virt,'none')]):
    x=740+i*150
    line(x,43,x+33,43,col,3,dash)
    txt(x+41,48,label,15,col,700)
views=['Front','Front right','Front left','Rear','Rear left','Rear right']
for i,c in enumerate(ROT):
    l=67+(i%3)*357
    top=124+(i//3)*257
    w,h=277,174
    X=lambda f:round(l+w*f/40,2)
    Y=lambda v:round(top+h*(upper-math.log10(v))/(upper-lower),2)
    txt(l,top-13,views[i],18,dark,700)
    txt(l+w,top-13,('0' if ROT[c]==0 else f'{ROT[c]:+d}')+'°',15,grey,400,'end')
    for j in range(lower,3):
        v=10**j
        line(l,Y(v),l+w,Y(v),'#8f9ca8' if j==0 else '#dce3e9',1.2,'3 3' if j==0 else 'none')
        txt(l-8,Y(v)+4,f'{v:g}',13,grey,400,'end')
    for f in range(0,41,10):
        txt(X(f),top+h+20,str(f),13,grey,400,'middle')
    for m,col,dash in [('original',orig,'6 4'),('virtual',virt,'none')]:
        vs=curves[c,m]
        element('polyline',points=' '.join(f'{X(t)},{Y(v)}' for t,v in enumerate(vs)),fill='none',
                stroke=col,stroke_width=2.6,stroke_dasharray=dash,stroke_linejoin='round')
        element('circle',cx=X(40),cy=Y(vs[-1]),r=3.5,fill=col)
line(32,606,1078,606,'#dce3e9')
txt(32,632,'Frame 0 is the injected start. The dotted line marks 1°. Stability is tested on each track over frames 36–40.',15,dark)
txt(32,654,'T565 development only   /   2 scenes × 4 update settings per view   /   Signed angles denote the coordinate change.',14)
ET.ElementTree(svg).write(root/'curves.svg',encoding='utf-8')
