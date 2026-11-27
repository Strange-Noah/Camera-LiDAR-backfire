"""Run unchanged CPU scoring with the existing authenticated Spatial admission."""
import sys,json,hashlib,runpy
from pathlib import Path
from ocamo.online_spatial.ops.frozen_reference.frozen_admission import read_authenticated,install_before_consumers,REGISTRY_PATH,REGISTRY,LEGACY_VALIDATE

def main():
 args=sys.argv[1:]
 if args.count('--cached-reference')!=1 or args.count('--condition-id')!=1 or '--predictions' in args:
  raise ValueError('This bridge is restricted to one existing frozen reference handoff')
 path=Path(args[args.index('--cached-reference')+1])/'manifest.json'
 manifest=json.loads(path.read_text())
 if manifest.get('condition_id') in REGISTRY['conditions']:
  manifest,_=read_authenticated(path);policy='Existing reviewed byte-pinned Spatial admission; no regenerated or replaced Q'
 else:
  LEGACY_VALIDATE(manifest);policy='Original strict canonical admission for identities outside the existing registry'
 if manifest['condition_id']!=args[args.index('--condition-id')+1]:raise ValueError('Frozen reference condition differs')
 install_before_consumers()
 print('AUTHENTICATED_SAVED_REFERENCE:'+json.dumps({'condition_id':manifest['condition_id'],'manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'registry_sha256':hashlib.sha256(REGISTRY_PATH.read_bytes()).hexdigest(),'policy':policy}),flush=True)
 runpy.run_module('ocamo.online_spatial.evaluate',run_name='__main__')

if __name__=='__main__':main()
