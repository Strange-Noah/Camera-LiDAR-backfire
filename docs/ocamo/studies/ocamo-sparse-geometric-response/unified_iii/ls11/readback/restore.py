"""Recover accepted scalar evidence. Use a new private directory on approved compute."""
import hashlib, json, re
from pathlib import Path

def recover(client, review_ref, target, *, raw=False):
    """client is an already authorized S3 client. Pin review_ref using RESTORE.md."""
    def read(ref):
        key = ref['key']
        assert key.startswith('projects/ocamo/sparse-geometric-response/')
        data = client.get_object(Bucket='ocamo-research', Key=key)['Body'].read()
        if len(data) != ref['bytes'] or hashlib.sha256(data).hexdigest() != ref['sha256']:
            raise ValueError('content mismatch')
        return data

    def put(name, data):
        p = root / name
        if root not in p.resolve().parents:
            raise ValueError('invalid member')
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('xb') as f:
            f.write(data)

    review = json.loads(read(review_ref))
    root = Path(target).resolve()
    root.mkdir(mode=0o700, exist_ok=False)
    for name, text in review['files'].items():
        data = text.encode()
        if hashlib.sha256(data).hexdigest() != review['hashes'][name]:
            raise ValueError('member mismatch')
        put('end/' + name, data)
    if not raw:
        return
    state = json.loads(read(review['previous']))
    for label, batch in state['work'].items():
        if not re.fullmatch(r'[A-Za-z0-9_-]+', label):
            raise ValueError('invalid label')
        entry = read(batch['entry'])
        # Keep just the three fields required to bind returned files to this job.
        r = json.loads(entry)
        put(label+'/receipt', json.dumps({k:r[k] for k in ('id','code','keymap')}).encode())
        put(label+'/state', json.dumps(batch['status']).encode())
        for key, ref in batch['status']['objects'].items():
            if not re.fullmatch(r'[A-Za-z0-9_-]+', key):
                raise ValueError('invalid task')
            put(label+'/'+key+'.gz', read(ref))
