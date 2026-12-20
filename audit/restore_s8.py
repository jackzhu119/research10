"""Restore the exact earlier frozen analysis from an authorized, local archive.
Usage: python audit/restore_s8.py PATH_TO_INPUT_ZIPS EMPTY_DIRECTORY
Files may be nested. Never interpret or execute unverified files.
"""
import json, hashlib, sys, os
from pathlib import Path
from zipfile import ZipFile

def digest(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()

def restore(source, dest):
    dest.mkdir(parents=True,exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError("destination must be empty")
    def obtain(name, expected):
        found = [p for p in source.rglob(name) if p.is_file() and digest(p)==expected]
        if not found:
            raise ValueError(f"Missing or changed input {name}")
        return found[0].resolve()
    def target(rel):
        output = (dest / rel).resolve()
        if not output.is_relative_to(dest.resolve()):
            raise ValueError(rel)
        output.parent.mkdir(parents=True,exist_ok=True)
        return output
    def materialize(name,sha,allowed=None):
        with ZipFile(obtain(name,sha)) as z:
            expected=json.loads(z.read("Checksums.json"))
            if len(z.namelist())!=len(expected)+1 or set(z.namelist())!=set(expected)|{'Checksums.json'}:
                raise ValueError(name)
            for key,h in expected.items():
                data=z.read(key)
                if hashlib.sha256(data).hexdigest()!=h:
                    raise ValueError(key)
                if allowed is None or key in allowed:
                    target(key).write_bytes(data)
    materialize('S8-Timing-Recovery.zip','873aebb8a6ef91493f31f9849104983e8d7ad927f837616ef0109c220d119363')
    pairs={f'output/S7/Stieger-later-{axis}-pairs.csv.gz' for axis in ['LR','UD']}
    materialize('S7-Complete.zip','c674265a62002e6363107c5a3f0d46fd6d0cfc12033d9fb871ff7b1fe9003fad',pairs)
    for key in pairs:
        if not target(key).is_file():raise ValueError(key)
    def read(name):return json.loads((dest/'checks'/name).read_bytes())
    hashes=read('S8-Source-Audit.json')
    spec=read('S8-Drive-Receipts.json')
    def link(src,rel):
        os.link(src,target(rel))
    event='StiegerEvents-Later.zip'
    link(obtain(event,hashes['trial_archive_sha256']),'output/StiegerEvents/'+event)
    rows=spec['files']
    if sorted(x['person'] for x in rows)!=list(range(1,63)):raise ValueError("roster")
    for x in rows:
        p=obtain(x['name'],x['sha256'])
        if p.stat().st_size!=x['bytes']:raise ValueError(x['name'])
        link(p,x['path'])
    print('Restored',len(rows),'native sessions,',sum(x['bytes'] for x in rows),'bytes, both S7 pair tables and the locked S8 code.')
if __name__=='__main__':
    restore(*map(Path, sys.argv[1:]))
