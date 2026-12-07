import gzip, hashlib, json, tarfile
from pathlib import PurePosixPath

def rows(payload,spec,archive_bytes,kind,expected):
    assert len(payload)==spec['bytes'] and hashlib.sha256(payload).hexdigest()==spec['sha256']
    offset=0
    selected={}
    for line in gzip.decompress(payload).splitlines():
        r=json.loads(line)
        path=PurePosixPath(r['path'])
        assert not path.is_absolute() and '..' not in path.parts
        h=tarfile.TarInfo(r['path']); h.uid=r['uid']; h.gid=r['gid']; h.mode=r['mode']
        sec, ns=divmod(r['mtime_ns'],10**9); h.mtime=sec
        h.pax_headers={'mtime':f'{sec}.{ns:09d}'}
        if r['type']=='directory': h.type=tarfile.DIRTYPE
        elif r['type']=='symlink': h.type=tarfile.SYMTYPE; h.linkname=r['link_target']
        elif 'hardlink_to' in r: h.type=tarfile.LNKTYPE; h.linkname=r['hardlink_to']
        else: assert r['type']=='file'; h.size=r['size']
        if kind=='tar': offset+=len(h.tobuf(tarfile.PAX_FORMAT))
        if r['path'] in expected:
            assert r['type']=='file' and 'hardlink_to' not in r and r.get('sha256')
            selected[r['path']]={'offset':offset,'bytes':h.size,'sha256':r['sha256']}
        offset+= ((h.size+511)//512)*512 if kind=='tar' else h.size
    if kind=='tar': assert ((offset+1024+10239)//10240)*10240==archive_bytes
    else: assert offset==archive_bytes
    return selected
