"""Within-track aggregation of diagnostic soft/hard views at selected epochs."""
import gzip, json, hashlib
import numpy as np
import pandas as pd
from pathlib import Path
def held(root):
 rows=[]
 for i in range(72,84):
  b=(root/f'response/{i}.gz').read_bytes()
  assert hashlib.sha256(b).hexdigest()==json.loads((root/f'response/{i}.verified').read_bytes())['sha256']
  rows.extend(json.loads(gzip.decompress(b))['rows'])
 df=pd.DataFrame(rows)
 assert len(df)==24960
 df['acc']=df.correct/df['count'];df['tie_fraction']=df.ties/df['count']
 df['on_visible']=(df.visible_mass>0).astype(float)
 df['scene']=df.i//6
 assert not df.duplicated(['model','seed','j','i','p','form']).any()
 cols=['zero','flat','span','amplitude','visible_mass','on_visible','acc','tie_fraction','regret','saturated','crowded']
 z=df.groupby(['scene','i','model','seed','form','p'])[cols].mean().reset_index()
 z.to_csv(root/'response_scenes.csv',index=False)
 z=z.groupby(['scene','i','model','form','p'],as_index=False)[cols].mean()
 by=z.groupby(['model','form','p'],as_index=False)[cols].mean()
 by['n']=12;by['frames']=480
 by.to_csv(root/'response_held.csv',index=False)
 print(by[by.form.eq('hard')][['model','p','zero','flat','visible_mass','acc','tie_fraction','regret']].round(5).to_string(index=False))
if __name__=='__main__':held(Path('joint'))
