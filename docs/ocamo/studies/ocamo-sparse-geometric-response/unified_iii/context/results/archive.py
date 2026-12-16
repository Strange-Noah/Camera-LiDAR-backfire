from store15 import *
import gzip
p=Path('closure16');c=Path('ctx')
audit=load(p/'audit');old=get(audit['prior'])
assert all(w['complete'] and w['release'] and not w['pending'] for w in old['work'].values())
assert old['locked'] and old['state']=='REVIEW_REQUIRED'
result={}
for name in ('frames_private.csv','detail_private.csv'):
 body=gzip.compress((p/name).read_bytes(),mtime=0,compresslevel=4)
 ref=dict(bytes=len(body),sha256=sha(body),key=root+'context/tables/'+sha(body)+'-'+name+'.gz')
 try:r.put_object(Bucket=bucket,Key=ref['key'],Body=body,IfNoneMatch='*')
 except r.exceptions.ClientError as e:
  if e.response['ResponseMetadata']['HTTPStatusCode']!=412:raise
 assert read(ref)==body
 result[name]=ref
orig=get(old['source'])
assert orig['code']['tables.py'].replace('from matrix import *','from matrix import *\nfrom store15 import r as storage').replace('try:r.put_object','try:storage.put_object').replace('except r.exceptions','except storage.exceptions')==(c/'tables.py').read_text()
updates={f.name:f.read_text() for f in [c/'tables.py',p/'analyze.py',p/'verify.py',p/'archive.py']}
recovery=persist('SGR_CONTEXT_TABLES_REPAIR',dict(prior=old['source'],reason='local stratum dictionary shadowed R2 handle during summary publication, no worker changes',overlays=updates,audit=audit,extra=result))
m=old|dict(tables=audit['tables'],source_repair=recovery,extras=result,state='MACHINE_READBACK_DONE',supersedes=audit['prior'])
ref=persist('SGR_CONTEXT_CONTINUATION',m)
assert get(ref)==m
dump(c/'latest',ref);dump(p/'machine',ref);print(ref)
