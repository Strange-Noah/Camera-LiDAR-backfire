"""Send a private CPU job through the installed Kaggle client. No GPU request."""
import os,sys,re
from kaggle import api
from kaggle.api.kaggle_api_extended import ApiSaveKernelRequest
tag=sys.argv[1]
if not re.fullmatch(r'v01-[a-z0-9-]+',tag):raise ValueError('tag')
r=ApiSaveKernelRequest()
r.slug=os.environ['OCAMO_KAGGLE_OWNER']+'/ocamo-'+tag
r.new_title='OCaMo '+tag
r.language='python'
r.kernel_type='script'
r.is_private=True
r.enable_gpu=False
r.enable_tpu=False
r.enable_internet=True
r.session_timeout_seconds=int(sys.argv[2])
r.text=sys.stdin.read()
compile(r.text,'pressure.py','exec')
with api.build_kaggle_client() as client:
    result=client.kernels.kernels_api_client.save_kernel(r)
    if getattr(result,'error',None):raise ValueError('provider error')
    print(result.ref,getattr(result,'version_number',None))

