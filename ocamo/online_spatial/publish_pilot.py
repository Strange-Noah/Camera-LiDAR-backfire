"""Root supervisor copies only this pilot's new outputs off ephemeral disk."""
import hashlib,json,os,shutil
from pathlib import Path
SOURCE=Path('/home/bfbaseline/results/online-spatial')
DEST=Path('/workspace/results/ocamo/2026-11-16-online-spatial/e2e/published')

def main(source_root=SOURCE,destination=DEST):
    if not source_root.exists():return
    destination.mkdir(parents=True,exist_ok=True);copied=0
    for source in source_root.rglob('*'):
        if not source.is_file() or source.is_symlink() or source.name.endswith('.part'):continue
        # Formatter JSON is disposable scratch, not a retained prediction format.
        # Mirroring it before CPU scoring deletes it would accumulate full JSON
        # copies on the volume and defeat the incremental storage budget.
        if any(part.startswith('formatted') and part!='formatted-receipt.json' for part in source.relative_to(source_root).parts):continue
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
