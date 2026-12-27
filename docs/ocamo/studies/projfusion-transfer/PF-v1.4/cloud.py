"""Private control plane. Explicit project endpoint from AWS_ENDPOINT_URL_S3, never copied to a worker."""
import boto3,os,json,hashlib,sys
from botocore.config import Config
s=boto3.Session(profile_name='r2-ocamo').client('s3',endpoint_url=os.environ['AWS_ENDPOINT_URL_S3'],region_name='auto',config=Config(signature_version='s3v4',s3={'addressing_style':'path'},retries={'max_attempts':3}))
B='ocamo-research'
def get(k,d=None):
 v=s.get_object(Bucket=B,Key=k)['Body'].read()
 if d:assert hashlib.sha256(v).hexdigest()==d
 return v
def meta(k):
 doc=json.load(open('v13/registry.json'))
 return json.loads(get(doc['prefix'].split(B+'/')[1]+k,doc['artifacts'][k]['sha256']))
