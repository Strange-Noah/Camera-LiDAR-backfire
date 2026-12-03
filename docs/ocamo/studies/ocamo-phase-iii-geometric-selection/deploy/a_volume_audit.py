import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1])
rows={}
for c in sorted(root.glob('N2-*')):
 if not c.is_dir():continue
 accepted=[]
 for p in sorted(c.glob('epoch-*.json')):
  v=json.loads(p.read_bytes()); epoch=v['epoch']; checkpoint=p.with_suffix('.pt')
  with checkpoint.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
  if actual!=v['checkpoint_sha256']:raise ValueError(p.name)
  for split,n in [('train',84),('validation',24)]:
   q=sorted((c/split/f'{epoch:02}').glob('*.json'))
   if len(q)!=n:raise ValueError(f'{c.name}/{split}/{epoch} incomplete')
  accepted.append({'epoch':epoch,'sha256':actual})
 if [r['epoch'] for r in accepted]!=list(range(1,len(accepted)+1)):raise ValueError('noncontiguous epochs')
 e=len(accepted)+1
 tail={}
 for split in ('train','validation'):
  files=sorted((c/split/f'{e:02}').glob('*.json'))
  tail[split]=[p.stem for p in files]
 latest=c/'latest.pt'
 sha=None
 if latest.is_file():
  with latest.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
 rows[c.name]={'accepted':accepted,'pending_epoch':e,'pending_receipts':tail,'latest_sha256':sha}
print(json.dumps({'conditions':rows,'downstream':{s:(root/(s+'.json')).is_file() for s in ('STAGE_V_FREEZE','STAGE_X_FREEZE','STAGE_R_FREEZE','FINAL_PRETEST_FREEZE','SCIENTIFIC_ACCEPTED')}},indent=2))
