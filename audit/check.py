"""Validate the public snapshot. Optional --mirror checks a local directory by content."""
import argparse
import csv
import hashlib
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
def rows(f):
    with (ROOT/f).open() as stream:
        return list(csv.DictReader(stream))
def digest(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()
def check(mirror=None):
    data=rows('catalog/files.csv')
    unique={x['key']:x for x in data}
    assert len(unique)==len(data)==2144
    volumes=Counter()
    blobs=set()
    for row in data:
        p=Path(row['relative_path'])
        assert not p.is_absolute() and '..' not in p.parts
        volumes[str(p.parent)]+=int(row['provider_bytes'])
        assert len(bytes.fromhex(row['sha256']))==32
        if row['hash_basis']=='binary':blobs.add(row['sha256'])
    assert sum(volumes.values())==90348338744
    assert len(blobs)==2108
    assert volumes=={r['collection']:int(r['provider_bytes']) for r in rows('catalog/collections.csv')}
    checked=rows('catalog/readback.csv')
    assert len(checked)==len(set(x['key'] for x in checked))
    for x in checked:
        row=unique[x['key']]
        assert x['sha256']==row['sha256'] and x['bytes']==row['provider_bytes']
    for x in rows('history/extracted.csv'):
        assert digest(ROOT/x['output'])==x['sha256']
        assert x['archive_sha256'] in blobs
    print(len(data),'files indexed,',len(blobs),'distinct binary objects,',len(checked),'binary readbacks')
    if mirror:
        present={digest(p) for p in mirror.rglob('*') if p.is_file()}
        print('Absent binary objects:',len(blobs-present))
        return not (blobs-present)
    return True
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--mirror',type=Path)
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    raise SystemExit(0 if check(args.parse_args().mirror) else 1)
