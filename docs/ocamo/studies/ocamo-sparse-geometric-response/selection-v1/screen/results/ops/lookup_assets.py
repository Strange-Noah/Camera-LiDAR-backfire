from hist import *
def schema(x):
 return list(x)[:35] if isinstance(x,dict) else (len(x),type(x[0]).__name__) if isinstance(x,list) and x else type(x).__name__
def walk(x,level=0):
 if level>6:return
 if isinstance(x,dict):
  for k,v in x.items():
   if re.fullmatch('s_a|s_c|scales|construction|directions|probe.*|radii|calibration|train_archive|source_index|motion|packets|raw|pointcloud',k): print('field',k,schema(v))
   if k in ('inputs','files','code','graph','indexes'):continue
   if k.isdigit() and k not in ['0','72']:continue
   walk(v,level+1)
 elif isinstance(x,list) and x:walk(x[0],level+1)
def small(k):
 a=get(root+k);assert sha(a).startswith(k.rsplit('_',1)[-1][:12])
 return json.loads(a)
