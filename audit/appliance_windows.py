"""S376. Read verified private Drive volumes. No subjects or signals in repository."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile
from collections import Counter

import numpy as np
from scipy.io import loadmat
from appliance import streams, parse
from appliance_native import catalog, describe, digest, sparse

BASE = Path(os.environ.get('SHM', '/dev/shm/r10tmp'))
CACHE = BASE / 'a376cache'
VIEWS = BASE / 's376features'
PHASE = {'DL':'CQ', 'EL':'CQ', 'TV':'LQ', 'BS':'Q', 'AC':'C'}


def windows(x, ticks):
    """500 Hz, 30 non-overlapping means. Remove one common offset per window."""
    grid = np.asarray(ticks)[:, None] + np.arange(-250, 500)
    assert grid.min() >= 0 and grid.max() < len(x)
    a = x[grid].astype('float64')
    assert np.isfinite(a).all()
    a = a.reshape(len(ticks), 30, 25, x.shape[1]).mean(2)
    return (a - a[:, :1]).astype('float32')


def decode(raw, r, src, rec):
    assert len(raw) == int(r['bytes']) and 'sha256:' + digest(raw) == r['identity']
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest() == r['author_blob']
    assert rec['source'][13:] == [digest(raw),r['author_blob']]
    sx, tx = ('sig','trig') if src.phase == 'C' else ('sig_vec','trigger')
    mat = loadmat(io.BytesIO(raw),variable_names=[sx,tx])
    x = np.ascontiguousarray(mat[sx].T)
    t = mat[tx].ravel()
    assert x.shape == (len(t), rec['source'][4]) and x.dtype == '<f4' and t.dtype == 'uint8'
    assert rec['hashes'] == [digest(x),digest(t)]
    assert rec['clock'] == sparse(src.key,t)
    for f in parse(rec)[0]:
        if not f.eligible:
            continue
        # Separate physical codes after the stimulation-start event from the instruction.
        ix = np.flatnonzero((t >= 1) & (t <= f.k))
        seq = ix[(ix > f.stimulation) & (ix < f.end)]
        cue = ix[(ix > f.start) & (ix < f.stimulation)]
        assert len(cue)==1 and t[cue[0]]==f.cue and tuple(t[seq])==f.digits
        assert tuple(seq)==f.ticks and len(seq)==10*f.k
        trace = x[seq[0]:seq[-1]+300].astype('float64')
        scale = np.median(np.abs(trace[5:]-trace[:-5]))
        yield dict(key=src.key, frame=f.number, person=src.person, phase=src.phase,
                   cue=f.cue-1, digits=t[seq]-1, ticks=seq-f.stimulation,
                   cue_lag=f.stimulation-f.prompt, scale=scale,
                   flash=windows(x,seq), instruction=windows(x,cue)[0])


def run(g, files, retire=False):
    rows = {r['dataset']+'/'+r['file']:r for r in catalog() if r['dataset'].endswith('-'+g)}
    records = {v['source'][0]:v for v in streams(json.loads((BASE/'s281'/(g+'.json')).read_bytes()))}
    out = VIEWS / g
    out.mkdir(parents=True,exist_ok=True)
    total = Counter()
    for p in files:
        rows_out = []
        checked = []
        with zipfile.ZipFile(p) as z:
            m = json.loads(z.read('manifest.json'))
            assert m['code'] == 'Appliance-'+g and p.name == '%s-%04d.zip'%(m['code'], m['index'])
            for row in m['items']:
                assert row['offset'] == 0 and row['source'].startswith('ms/')
                key = row['source'][3:]
                ref = rows[key]
                assert row['member']=='data/'+row['source']
                assert ref['identity']=='sha256:'+row['sha256']
                obj = describe(ref)
                if obj is None or obj.phase not in PHASE[g]:
                    continue
                sig = z.read(row['member'])
                rows_out.extend(decode(sig,ref,obj,records[obj.key]))
                checked.append(obj.key)
        data = {k:np.stack([r[k] for r in rows_out]) for k in rows_out[0]} if rows_out else {}
        data.update(verified=np.array(checked,dtype='U20'))
        dest = out / ('%04d.npz'%m['index'])
        tmp = dest.with_suffix('.tmp')
        with tmp.open('wb') as w:
            np.savez(w,**data)
        with np.load(tmp,allow_pickle=False) as a:
            assert set(a)==set(data) and all(np.array_equal(a[k],v) for k,v in data.items())
        if dest.exists():
            assert digest(tmp.read_bytes())==digest(dest.read_bytes())
            tmp.unlink()
        else:
            tmp.replace(dest)
        total['streams']+=len(checked)
        total['blocks']+=len(rows_out)
        if retire:
            from appliance_epoch_bag import extract
            extract(g,p,records)
            assert p.parent==CACHE and not p.is_symlink()
            p.unlink()
    return dict(total)


def check(g):
    records = {v['source'][0]:v for v in streams(json.loads((BASE/'s281'/(g+'.json')).read_bytes()))
               if v['source'][0][4] in PHASE[g]}
    files, blocks = [], []
    for p in sorted((VIEWS/g).glob('*.npz')):
        with np.load(p,allow_pickle=False) as a:
            files.extend(a['verified'].tolist())
            if 'key' in a:
                assert np.isfinite(a['flash']).all()
                blocks.extend(zip(a['key'].tolist(),a['frame'].tolist()))
    assert sorted(files)==sorted(records), (len(files),len(records))
    expected = [(key,f.number) for key,r in records.items() for f in parse(r)[0] if f.eligible]
    assert sorted(blocks)==sorted(expected)
    print(g,len(files),len(blocks),flush=True)


if __name__=='__main__':
    g = sys.argv[1]
    if sys.argv[2]=='check':
        check(g)
    else:
        names = [CACHE/('Appliance-%s-%04d.zip'%(g,int(i))) for i in sys.argv[2:]]
        print(g,run(g,names,retire=True),flush=True)
