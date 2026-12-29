"""S593. Download ledgered EDF exports from the pinned public NEMAR release."""
import json
from concurrent.futures import ThreadPoolExecutor
from rest_sources import BASE,ROOT,digest
from nemar_screen import fetch,HOST

URI=HOST+'nm000250/v1.0.6/'
DEST=BASE/'s593raw'


def manifest():
    f=DEST/'manifest.json'
    fetch(URI+'manifest.json',f)
    if digest(f)!='311c9b13f007d615d26f172303fd0133343eb31d4530b28d823e56b47f502e7d':
        raise ValueError('Changed manifest')
    rows=[]
    for z in json.loads(f.read_bytes()):
        path=z['path']
        if not path.startswith(tuple('sourcedata/sub-'+str(p)+'/'for p in (76,77,78))):continue
        assert path.endswith('_eeg.edf')and z['bytes_url']==URI+path and z['checksum_algorithm']=='sha256'
        assert '..'not in path and z['size']<20000000
        rows.append(z)
    assert len(rows)==18
    return rows


def load(z):
    f=DEST/z['path']
    fetch(z['bytes_url'],f)
    assert f.stat().st_size==z['size']and digest(f)==z['checksum']
    return f.stat().st_size


if __name__=='__main__':
    with ThreadPoolExecutor(3)as p:print('bytes',sum(p.map(load,manifest())))
