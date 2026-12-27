"""Stream one original nuScenes archive from its checked private R2 parts.

Run only on an authorized, disposable cloud node. No sensor data to the controller.
"""
import argparse
import hashlib
import json
import urllib.parse
import sys
from contextlib import closing

def restore(s,bucket,spec,out):
    full=hashlib.sha256()
    offset=0
    for i,part in enumerate(spec['parts']):
        if part['offset']!=offset or part['index']!=i:
            raise ValueError('non-contiguous manifest')
        raw=s.get_object(Bucket=bucket,Key=part['key'])
        with closing(raw['Body']) as body:
            chunk=body.read(part['bytes']+1)
        if len(chunk)!=part['bytes'] or hashlib.sha256(chunk).hexdigest()!=part['sha256']:
            raise ValueError('part integrity failure '+str(i))
        full.update(chunk)
        if out is not None:out.write(chunk)
        offset+=len(chunk)
    if offset!=spec['size'] or full.hexdigest()!=spec['sha256']:
        raise ValueError('archive integrity failure')
    return offset,full.hexdigest()

if __name__=='__main__':
    import botocore.session
    p=argparse.ArgumentParser()
    p.add_argument('registry',help='s3://bucket/path/to/verified-registry.json')
    p.add_argument('registry_sha256')
    p.add_argument('name')
    p.add_argument('--verify-only',action='store_true')
    args=p.parse_args()
    loc=urllib.parse.urlparse(args.registry)
    if loc.scheme!='s3' or not loc.netloc or loc.query:
        p.error('invalid registry location')
    client=botocore.session.get_session().create_client('s3',region_name='auto')
    doc=client.get_object(Bucket=loc.netloc,Key=loc.path.lstrip('/'))['Body'].read()
    if hashlib.sha256(doc).hexdigest()!=args.registry_sha256:
        p.error('registry checksum mismatch')
    selected,=[x for x in json.loads(doc)['archives'] if x['name']==args.name]
    print(restore(client,loc.netloc,selected,None if args.verify_only else sys.stdout.buffer),file=sys.stderr)
