"""Root supervisor copies only this pilot's new outputs off ephemeral disk."""
import fcntl,hashlib,json,os,shutil
from pathlib import Path
SOURCE=Path('/home/bfbaseline/results/online-spatial')
DEST=Path('/workspace/results/ocamo/2026-11-16-online-spatial/e2e/published')

def retained(source,source_root):
    return source.is_file() and not source.is_symlink() and not source.name.endswith('.part') and not source.name.startswith('.pending-') and source.name!='.publisher.lock' and not any(part.startswith('formatted') and part!='formatted-receipt.json' for part in source.relative_to(source_root).parts)

def main(source_root=SOURCE,destination=DEST):
    if not source_root.exists():return
    # Main thread, periodic publisher and independent cleanup can overlap.
    # Use the POSIX home filesystem, never an advisory lock on the network volume.
    with (source_root/'.publisher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return publish_locked(source_root,destination)


def publish_locked(source_root,destination):
    destination.mkdir(parents=True,exist_ok=True);copied=0
    owner=source_root/'owner.json';packed=owner.exists() and json.loads(owner.read_text()).get('storage_format')=='packed-predictions-v1'
    if packed:
        from ocamo.online_spatial.packed_persistence import publish_predictions
        for root in (source_root/'predictions').glob('*'):
            if root.is_dir():publish_predictions(root,destination/'predictions'/root.name)
    for source in source_root.rglob('*'):
        if not retained(source,source_root):continue
        relative=source.relative_to(source_root)
        if packed and relative.parts[0]=='predictions' and (source.suffix=='.npz' or source.name.endswith('.receipt.json') or source.name=='geometry.jsonl'):continue
        # Formatter JSON is disposable scratch, not a retained prediction format.
        # Mirroring it before CPU scoring deletes it would accumulate full JSON
        # copies on the volume and defeat the incremental storage budget.
        before=source.stat();relative=source.relative_to(source_root);target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True)
        if source.suffix=='.json':
            try:json.loads(source.read_text())
            except (ValueError,OSError):continue
        if target.exists() and target.stat().st_size==before.st_size and target.stat().st_mtime_ns==before.st_mtime_ns:continue
        part=target.with_name(target.name+'.part');shutil.copy2(source,part);after=source.stat()
        if before.st_size!=after.st_size or before.st_mtime_ns!=after.st_mtime_ns:part.unlink();continue
        part.replace(target);copied+=1
    print('PILOT_FILES_PERSISTED',copied,flush=True)

if __name__=='__main__':main()
