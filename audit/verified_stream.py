"""Join the two locked acquisitions without another copy of raw EEG.
Per-file source verification is mandatory. A lost HTTP request cannot
silently drop a participant. Interrupted range reads are resumable.
"""
import sys,time
from pathlib import Path
import session_long as source
import constant_source as extra
import requests

S=source.BASE
source.TMP=S/'s664joint'


def both(key,trials):
    if not (extra.PHYS/(key+'.npz')).exists():
        extra.put(key,[extra.block(trials,1000)])


def remaining(key):
    long=(source.L/(key+'.npz')).exists()
    ready=(extra.PHYS/(key+'.npz')).exists()
    if not long:return source.lee(key,both)
    if not ready:return extra.example(key)
    return None


def drive(key):
    row,expected=source.info(key)
    path=S/'s573raw'/source.MI/row['file']
    assert not path.is_symlink()and source.sha(path)==expected
    if (S/'s675quiet'/'share_reads').is_file() and key.endswith('-2-test'):
        from digital_source import lee_path
        lee_path(key,path)
    # This job owns the file only once its range reader has exited. Release
    # any incomplete copy only if all bytes are an exact prefix of the archive.
    for base in [source.TMP,extra.TEMP]:
        partial=base/source.MI/row['file']
        partial=partial.with_name('part-'+partial.name)
        if partial.exists():
            assert not partial.is_symlink()and partial.resolve().is_relative_to(base.resolve())
            with partial.open('rb')as frag,path.open('rb')as whole:
                while data:=frag.read(1048576):
                    if data!=whole.read(len(data)):raise IOError('Source prefix mismatch')
            partial.unlink()
    if not (source.L/(key+'.npz')).exists():
        # Point the temporary lookup at an already verified restored copy.
        # Use a hard link so the archive readback path remains untouched.
        import os
        loc=source.TMP/source.MI/row['file']
        loc.parent.mkdir(parents=True,exist_ok=True)
        if not loc.exists():os.link(path,loc)
        return source.lee(key,both)
    with path.open('rb')as fp:return extra.from_mat(key,fp,expected)


def bulk(start,stop):
    for k in extra.trials('OpenBMI')[start:stop]:
        for attempt in range(4):
            try:
                v=remaining(k)
                if v is not None:print(k,'verified',*v[1:],flush=True)
                break
            except requests.RequestException as e:
                print(k,'retry',attempt+1,type(e).__name__,getattr(e.response,'status_code',None),flush=True)
                if attempt==3:raise RuntimeError('Read back from archive: '+k)from None
                time.sleep(45*(attempt+1))


if __name__=='__main__':
    if sys.argv[1]=='drive':print(drive(sys.argv[2]))
    elif sys.argv[1]=='batch':bulk(*map(int,sys.argv[2:4]))
    else:raise ValueError()
