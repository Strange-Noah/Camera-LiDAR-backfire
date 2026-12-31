"""Control-host only. Issues input-only grants; no provisioning or remote writes."""
from plan import *
import os,time
PREFIX='projects/ocamo/sparse-geometric-response/'
BUCKET='ocamo-research'
MOTION='28edc409758446db30b83d19f35c5624370b7336d9400e70aaa4940ec55c4842'
def get_reg(c):
    with c.get_object(Bucket=BUCKET,Key=PREFIX+'ABC-v1.1/REGISTRATION_'+REG[:12]+'.json')['Body'] as f:
        b=f.read(4023370)
    insist(sha(b)==REG and len(b)==4023369,'registration')
    return json.loads(b)
def grant(c,reg,i,expiry,raw=None):
    insist(i in TRACKS and list(TRACKS)==reg['config']['inner'] and reg['config']['test_locked'],'scope')
    a,refs=reg['inputs'][str(i)]
    tr=a['track']
    insist(tr['partition']=='train' and int(a['i'])==i and len(set(tr['tokens']))==40,'track')
    meta=dict(tokens=tr['tokens'],condition=tr['condition'],i=i,camera=tr['camera'],K=a['K'],
              scene=reg['scenes']['inner'][str(i)])
    needs={'geometry':refs['geometry']}
    for j in range(N):
        for p in ['im','x']:
            needs[p+str(j)]=refs[p+str(j)]
    if raw is not None:
        insist(i in CLOCK_TRACKS and len(raw)==N,'clock input scope')
        meta['packets']=[]
        for j,b in enumerate(raw):
            insist(b['token']==tr['tokens'][j],'packet mismatch')
            needs['pc'+str(j)]=b['ref']
            meta['packets'].append({k:b[k] for k in ('token','time','lidar','motion')})
    objects={}
    for name,r in needs.items():
        ttl=int(expiry-time.time())
        insist(0<ttl<=15120,'bad expiry')
        insist(len(r['sha256'])==64 and r['bytes']>0 and r['key'],'bad reference')
        hdr={}
        if 'offset' in r:
            hdr['Range']='bytes=%d-%d'%(r['offset'],r['offset']+r['bytes']-1)
        url=c.generate_presigned_url('get_object',Params=dict(Bucket=BUCKET,Key=r['key'],**hdr),ExpiresIn=ttl)
        objects[name]=dict(headers=hdr,url=url,sha256=r['sha256'],size=r['bytes'])
    return dict(meta=meta,objects=objects,registration=REG,expiry=expiry)
def stage(c,dest,expiry,extra):
    reg=get_reg(c)
    dest.mkdir(mode=0o700,exist_ok=False)
    digests={}
    if extra:
        insist(set(extra)<=set(map(str,CLOCK_TRACKS)),'unknown extra tracks')
        code=reg['code']['motion.py'].encode()
        insist(sha(code)==MOTION,'motion drift')
        (dest/'motion.py').write_bytes(code)
    for i in TRACKS:
        x=enc(grant(c,reg,i,expiry,extra.get(str(i))))
        (dest/f'{i}.json').write_bytes(x)
        digests[str(i)]=sha(x)
    index=enc(digests)
    (dest/'index.json').write_bytes(index)
    print(sha(index))
if __name__=='__main__':
    import argparse,boto3
    from botocore.config import Config
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('expiry',type=int)
    p.add_argument('--raw',type=Path)
    args=p.parse_args()
    os.umask(0o077)
    c=boto3.Session(profile_name='r2-ocamo').client('s3',region_name='auto',
        endpoint_url=os.environ['OCAMO_ENDPOINT'],config=Config(signature_version='s3v4',
        s3={'addressing_style':'path'},retries={'total_max_attempts':3}))
    stage(c,args.dest,args.expiry,json.loads(args.raw.read_bytes()) if args.raw else {})
