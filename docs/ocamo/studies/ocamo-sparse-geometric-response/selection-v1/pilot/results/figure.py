"""Render timing-only comparisons. No sensor data required."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET
here=Path(__file__).resolve().parent
j=json.loads((here/'timing.json').read_bytes())
d=json.loads((here/'estimate.json').read_bytes())['estimates']
f=j['diagnostic'];b=j['main_bank']['total'];lp=f['lp']['total'];qp=f['qp']['total']
audit=j['inclusive_s']['diagnostic.py.audit']['total']
values=[
    ('Strict + relaxed QP',qp),('D and H response banks',b),('1B outside LP and QP',audit-lp-qp),
    ('Input checks and restore',j['inclusive_s']['inputs.py.download']['total']),('LP',lp)]
values.append(('Other work',j['pilot_elapsed_s']-sum(x[1] for x in values)))
assert all(0<t<j['pilot_elapsed_s'] for _,t in values)
svg=ET.Element('svg',dict(xmlns='http://www.w3.org/2000/svg',viewBox='0 0 1100 626',width='1100',height='626'))
ET.SubElement(svg,'title').text='SGR six-frame engineering pilot and serial extrapolations'
def elem(tag,**params):
    return ET.SubElement(svg,tag,{k.replace('_','-'):str(v)for k,v in params.items()})
def box(x,y,w,h,c):
    elem('rect',x=x,y=y,width=round(w,3),height=h,fill=c)
def label(x,y,v,size=15,color='#435964',weight=400,anchor='start'):
    elem('text',x=x,y=y,fill=color,font_family='Arial, Helvetica, sans-serif',font_size=size,font_weight=weight,text_anchor=anchor).text=v
dark='#142c39';teal='#006b72';orange='#b75722'
box(0,0,1100,626,'#ffffff')
label(35,40,'SGR   /   What took time on one CPU core?',26,dark,700)
label(35,68,'Measured on six consecutive frames. The 26-center diagnostic ran on the first frame only.',17)
label(35,113,'Pilot wall time',19,dark,700)
label(537,113,'Response bank by frame',19,dark,700)
for i,(k,t) in enumerate(values):
    y=141+i*34
    label(35,y+12,k)
    box(223,y,224,14,'#edf2f3')
    box(223,y,224*t/50,14,orange if not i else teal)
    label(508,y+12,f'{t:.2f} s',15,dark,600,'end')
frames=j['per_frame']
for tick in range(4):
    y=322-51*tick
    box(581,y,469,1,'#d8e1e4')
    label(567,y+5,f'{tick} s',13,'#435964',400,'end')
for i,r in enumerate(frames):
    x=598+i*78
    t=r['bank_s'];h=t*51
    box(x,322-h,44,h,teal)
    label(x+22,312-h,f'{t:.3f}',14,dark,600,'middle')
    label(x+22,345,str(i+1),14,dark,400,'middle')
label(35,367,f"Total {j['pilot_elapsed_s']:.2f} s, including input restore. QP consumed {qp/j['pilot_elapsed_s']:.1%} of that interval.",15,dark,600)
box(35,390,1025,1,'#b2c6ce')
label(35,426,'Projected serial workloads',19,dark,700)
label(35,452,'Scenario',14)
for x,v in [(439,'Lighter'),(684,'Planning'),(1028,'Heavier')]:label(x,452,v,14,'#435964',400,'end')
for i,(k,v) in enumerate([('originals_only','12 original starts'),('screen','36 paired events'),('full','Full matrix')]):
    y=480+i*31
    label(35,y,v,16,dark)
    for x,m in [(439,'lighter'),(684,'planning'),(1028,'heavier')]:
        e=d[k][m]
        label(x,y,f"{e['hours']:.2f} h   /   ${e['usd']:.3f}",16,teal if m=='planning' else dark,700 if m=='planning' else 400,'end')
label(35,582,'Rates use the same 2-vCPU Pod with one core in use and 8 GB of temporary disk. No parallel speedup assumed.',14)
label(35,605,'Only the engineering pilot ran. The three scenarios show sensitivity to budgeting assumptions.',14)
ET.ElementTree(svg).write(here/'timing.svg',encoding='utf-8')
