"""Local optional S119 provenance audit. Writes no EEG, paths or authorization data."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,json,zipfile,hashlib,csv
import pandas as pd
from public_files import ROOT,rows
from direct_stieger import ledger,sha

def readjson(f):
    return json.loads(f.read_bytes())

def clock_index(base):
    local=base/'s8'
    drive={r['sha256'] for r in csv.DictReader((ROOT/'catalog/files.csv').open())}
    idx={}
    for r in readjson(local/'checks/S8-Drive-Receipts.json')['files']:
        name=r['name'].replace('-Clock-and-Cursor.zip','.mat')
        assert name not in idx and r['private'] and r['readback'] and r['sha256'] in drive
        idx[name]=(local/r['path'],r['sha256'],r['bytes'],'S8',None)
    assert len(idx)==62
    for step in ('6-7','8-9-10-11'):
        for r in readjson(local/f'output/S10Source/receipt-{step}.json'):
            assert r['name'] not in idx and r['verified']
            idx[r['name']]=(local/r['path'],r['local_sha256'],r['size'],'S10',r['fields'])
    assert len(idx)==350
    return idx

def checkclock(detail,meta,p,v):
    f,digest,length,origin,prev=detail
    assert f.stat().st_size==length and sha(f)==digest
    with zipfile.ZipFile(f) as z:
        m=json.loads(z.read('Provenance.json'))
        assert m['person']==p and m['visit']==v and m['source']['name']==meta['name']
        assert (m['source']['computed_md5'] or m['source']['supplied_md5'])==meta['md5'] and m['source']['size']==meta['size']
        assert m['native_trialdata_sha256']==meta['trial_sha256']
        assert set(m['source_fields_sha256'])=={'positiony','positionx','time','SRATE'}
        if prev:assert prev==m['source_fields_sha256']
        for k,h in m['source_fields_sha256'].items():
            with z.open(k+'.miMATRIX') as g:assert hashlib.file_digest(g,'sha256').hexdigest()==h
    return dict(clock=origin,clock_bytes=length,clock_sha256=digest,fields=4)

def unit(job):
    (p,v),m,direct,base,idx=job
    name=m['name'];t=ledger()[name]
    stage='compact' if v<=4 else 'central'
    key=Path(f'V{v:02}/S{p:02}.npz')
    path=base/stage/key;r=readjson(path.with_suffix('.json'))
    assert r['name']==name and r['bytes']==m['size']==int(t['bytes'])==direct['bytes']
    assert r['publisher_md5']==m['md5'] and r['trialdata_compared']
    assert r['sha256_original']==t['sha256']==direct['sha256']
    assert r['trials']==m['trials']==int(t['n'])==direct['trial_count']
    assert int(t['updates'])==direct['updates']
    cache=base/'repr/Stieger'/Path(name).with_suffix('.npz')
    c=readjson(cache.with_suffix('.json'))
    assert c['version']==2 and c['sha256']==r['sha256_original'] and c['derived']==sha(cache)
    if v<=4:
        for k,h in r['derivatives'].items():assert sha(base/k/key)==h
        b=r
        clock=dict(clock='original',clock_bytes=0,clock_sha256='',fields=0)
    else:
        assert sha(path)==r['sha256_cache']
        aux=path.with_name(path.stem+'-audit.npz')
        b=readjson(aux.with_suffix('.json'))
        assert b['sha256_original']==r['sha256_original'] and b['aux_sha256']==sha(aux)
        clock=checkclock(idx[name],m,p,v)
    assert b['name']==name and b['version']==2
    assert b['within']+b['across']==r['trials']-1
    assert b['within']==b['within_equal'] and b['across_equal']==0
    assert b['overlap_values']==b['within']*1001*b['scalp_channels']
    return dict(source=name,person=p,visit=v,bytes=r['bytes'],publisher_md5=m['md5'],sha256=t['sha256'],
        trials=r['trials'],updates=c['updates'],trialdata_equal=r['trialdata_compared'],**clock,
        **{k:b[k] for k in ('scalp_channels','within','within_equal','across','across_equal','within_equal_1000',
                       'across_equal_1000','across_supported_1000','overlap_values','unexpected_tail')})

def run(base,dest):
    t=pd.read_csv(dest/'originals.csv').set_index('source').to_dict('index')
    rr=rows()
    basis=pd.read_csv(ROOT/'catalog/stieger_v1.csv').set_index('name').md5_basis
    assert len(t)==len(rr)==598
    idx=clock_index(base)
    with ThreadPoolExecutor(3) as pool:
        r=pd.DataFrame(pool.map(unit,[(k,m,t[m['name']],base,idx) for k,m in sorted(rr.items())]))
    r['md5_basis']=r.source.map(basis)
    assert r.md5_basis.value_counts().to_dict()=={'computed':596,'supplied':2}
    assert len(r)==r.source.nunique()==r.sha256.nunique()==598
    print(r.groupby('clock')[['bytes','trials','within','within_equal','across','across_equal_1000','overlap_values','clock_bytes']].sum().to_string())
    print(r[['bytes','trials','within','within_equal','across','across_equal_1000','overlap_values','clock_bytes','unexpected_tail']].sum().to_dict())
    r.to_csv(dest/'join.csv',index=False)

if __name__=='__main__':
    if not __debug__:raise SystemExit('Turn on checks')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path);p.add_argument('dest',type=Path)
    a=p.parse_args();run(a.base,a.dest)
