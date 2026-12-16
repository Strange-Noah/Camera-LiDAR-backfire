"""Archive figures from accepted scalar records only."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','svg.hashsalt':'LS11','axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':12,'text.color':'#15314c','axes.labelcolor':'#15314c','axes.edgecolor':'#bbcbd7','xtick.color':'#465972','ytick.color':'#465972'})
p=Path(__file__).parent
read=lambda n:list(csv.DictReader((p/(n+'.csv')).open()))
def output(f,name):
 f.savefig(p/(name+'.svg'),metadata={'Date':None},bbox_inches='tight');plt.close(f)
def panel(title,note):
 f,a=plt.subplots(1,2,figsize=(11.7,4.6))
 f.subplots_adjust(left=.075,bottom=.21,right=.98,top=.76,wspace=.25)
 f.text(.045,.93,title,fontsize=16,weight='bold')
 f.text(.05,.025,note,fontsize=9)
 for t in a:t.grid(axis='y',color='#e5ecf1');t.set_axisbelow(True)
 return f,a
pal=['#007f79','#cc611f','#385b9e','#a84d87']
f,(a,b)=panel('F12   |   Stable recovery remained rare','Two Train holdout trajectories, one per scene. Each direction shares the same physical observations. Failures stay in the denominator until the event ends.')
v=read('holdout_rows')
for col,(m,w) in zip(pal,[('shared','W0'),('C0','W1'),('C2','W1'),('C3','W1')]):
 q=[z for z in v if z['w']==w and z['model']==m and z['state']!='-1']
 far=[z for z in q if z['band']=='far'];t=sorted(float(z['entry']) for z in far if z['stable']=='True')
 a.step([0]+t+[max(float(z['H']) for z in far)],[0]+[100*(j+1)/36 for j in range(len(t))]+[100*len(t)/36],where='post',color=col,lw=2,label=m+' '+w)
 y=[]
 for r in [0,.25,.5,1,2,5,10]:
  d=[z for z in q if float(z['radius'])==r];key='preserved' if r<=1 else 'stable'
  y.append(100*sum(z[key]=='True' for z in d)/len(d))
 b.plot(range(7),y,'o-',color=col,lw=1.8,ms=4,label=m)
a.set(title='Final stable entry  •  36 far events per arm',xlabel='Seconds since perturbation',ylabel='Cumulative share (%)',ylim=(-1,26));a.legend(frameon=False,loc='upper left',ncol=2,fontsize=8)
b.set(title='Preserved at ≤1°  /  stable beyond 1°',xlabel='Initial angle (degrees)',ylabel='Success (%)',xticks=range(7),xticklabels=['0','.25','.5','1','2','5','10']);b.axvline(3.5,color='#a0adb8',ls='--');output(f,'recovery')
f,(a,b)=panel('Finite-bank separation and the fitting gap','Left: far recovery only. Right: 12 Train base frames per radius, one seed. Points show best margin witnesses. L4–L7 have no accepted measurements.')
d=[r for r in read('domain_checks') if r['group']=='recovery']
a.bar(['B-'+q['domain'] for q in d],[float(q['median_margin']) for q in d],color=pal)
a.set(title='Far recovery  •  median certified margin',ylabel='Unit-mass objective difference')
d=read('fit_checks')
for level,col in zip(['2','3'],pal):
 y=[float(r['fidelity']) for r in d if r['level']==level and r['w']=='W1' and r['objective']=='hinge']
 b.plot([0,1,2],y,'o-',color=col,label='L'+level,lw=2)
b.axhline(.8,color='#526579',ls='--',label='FIT-PASS threshold');b.set(ylim=(0,1),title='W1 direct margin  •  median fidelity',xticks=[0,1,2],xticklabels=['0°','0.5°','5°'],ylabel='Best observed margin / B-05 margin');b.legend(frameon=False,ncol=3,fontsize=8);output(f,'margin')
v=read('failure_examples')
f,axes=plt.subplots(5,2,figsize=(11,9),sharex=True);f.subplots_adjust(top=.9,bottom=.1,hspace=.25,wspace=.17)
f.text(.05,.95,'Historical Validation   |   C0 F12 decisions',fontsize=16,weight='bold')
for idx,i in enumerate([12,14,17,19,20]):
 a,b=axes[idx];d=[r for r in v if int(r['track'])==i];x=[float(r['time']) for r in d]
 a.step([0]+x,[float(d[0]['before'])]+[float(r['after']) for r in d],where='post',color=pal[0],lw=1.7);a.axhline(1,color=pal[1],ls='--',lw=1);a.set_ylabel('%03d'%i)
 for c,k in enumerate(['G','D']):b.plot(x,[float(r[k]) for r in d],lw=1.25,color=pal[2+c],label=k)
 if not idx:a.set_title('Error (degrees)  /  1° threshold');b.set_title('Opportunity G and ranking regret D (degrees)');b.legend(loc='upper right',ncol=2,frameon=False)
for a in axes[-1]:a.set_xlabel('Time from arrival (s)')
f.text(.04,.015,'Five diagnostic tracks, 40 frames each. Return proxy on the archived observation clock. Decisions are shown on each method’s own path.',fontsize=9)
output(f,'decisions')
