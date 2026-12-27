"""S565. Physical sources on two external acquisitions, identified by digest."""
import json, re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from first_order import BASE, tab
from matrix_replication import objects, META, PATH, readgit
from external_sources import retrieve, checked

LEE = 'nm000323'
SCP = 'on006593'
STAGE = BASE/'s565raw'
STORE = BASE/'s565views'
CHECK = BASE/'s565checks'
COMMON = ['Cz', 'P3', 'Pz', 'P4']


def ident(row):
    stem = Path(row['file']).name
    if row['dataset'] == LEE:
        m = re.fullmatch(r'sub-(\d+)_ses-(\d+)_task-p300_acq-(train|test)_run-([14])_eeg.bdf', stem)
        p, v, b, r = m.groups()
        assert (b == 'train') == (r == '1')
        return int(p), int(v), b
    return int(re.match(r'sub-S(\d+)_', stem)[1]), 1, 'cal'


def source(ds):
    ext = ('.eeg','.vhdr','.vmrk') if ds == SCP else ('.bdf',)
    a = sorted([r for r in objects(ds) if r['file'].endswith(ext)], key=ident)
    assert len(a) == (63 if ds == SCP else 216)
    assert all(v['identity'].startswith('sha256:') for v in a)
    return a


def get(row):
    for attempt in range(6):
        try:
            v = retrieve((STAGE, row))
            assert v['identity'] == 'sha256:'+v['sha256']
            return v
        except (IOError, requests.RequestException):
            if attempt == 5:
                raise
            time.sleep(42)


def batch(tag, lo=1, hi=54):
    if tag == 'mat':
        rows = [q for q in objects(LEE) if q['file'].endswith('sess01_subj01_EEG_ERP.mat')]
        assert len(rows)==1
    else:
        ds = LEE if tag=='erp' else SCP
        rows = [a for a in source(ds) if lo <= ident(a)[0] <= hi]
        if ds == SCP:
            misc = [a for a in objects(ds) if a['file'].startswith('sourcedata/') and
                     a['file'].endswith(('symbol_positions.json','parameters.json'))]
            assert len(misc) == 2
            readgit(META/ds, ds, 'v1.0.0', misc)
            assert (META/(ds+'-commit.txt')).read_text().strip() == '1612915b85a85a76448a3ffab49a499fa8d4e09c'
    with ThreadPoolExecutor(5) as pool:
        out = list(pool.map(get, rows))
    CHECK.mkdir(exist_ok=True)
    (CHECK/f'sources-{tag}-{lo:02d}-{hi:02d}.ndjson').write_text(
        ''.join(json.dumps(v,sort_keys=True)+'\n' for v in out))
    print('checked', tag, lo, hi, len(out), sum(v['bytes'] for v in out), flush=True)


if __name__ == '__main__':
    import sys
    batch(sys.argv[1], *(int(v) for v in sys.argv[2:]))
