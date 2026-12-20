"""Download original Stieger trajectory fields only, from a restored S8 directory.
Usage from restored S8 root: PYTHONPATH=code python /path/to/src/acquire.py 6 7
Referenced originals: Stieger et al. doi:10.6084/m9.figshare.13123148.v1 CC BY 4.0.
Trials must match the independently archived field bytes. Partial streams use
the archived dual-start, dual-dictionary checks. No new score is computed here.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys,time,traceback,os
from zipfile import ZipFile
import s8_source as src

sha=src.sha
TRIAL=Path('output/StiegerEvents/StiegerEvents-Later.zip')
LOCK='e956621a575e8048f0ae058a33e7fa0b40d78ced66a13b66a147cbe19b43b1f7'
P=Path('output/S10Source')
def check(f,name):
    with ZipFile(f) as z:
        m=json.loads(z.read('Provenance.json'))
        assert m['source']['name']==name
        assert sha(src.load_trial(name,TRIAL))==m['native_trialdata_sha256']
        for k,h in m['source_fields_sha256'].items():
            assert sha(z.read(k+'.miMATRIX'))==h
    return m
def fetch(name):
    p=P/(name[:-4]+'-Clock-and-Cursor.zip')
    at=time.monotonic()
    for step in range(3):
        try:
            if not p.exists():
                src.recover(name,P,TRIAL,LOCK)
            m=check(p,name)
            return dict(name=name,verified=True,path=str(p),size=p.stat().st_size,
                local_sha256=sha(p.read_bytes()),fields=m['source_fields_sha256'],
                elapsed=round(time.monotonic()-at,2),attempt=step+1,method=m['extraction']['method'])
        except Exception as exc:
            # Never log credentials or redirected signed addresses.
            detail=f'{type(exc).__name__} {str(exc).split("https:")[0][:130]}'
            print('attempt',step+1,name,detail,flush=True)
            if isinstance(exc,ValueError) and 'bounded ranges' in detail:break
            if step<2:time.sleep(2**(step+1))
    return dict(name=name,verified=False,error=detail)

def main(visits):
    assert __debug__ and sha(TRIAL.read_bytes())==LOCK
    assert sha(src.PUBLISHER.read_bytes())==json.loads(Path('protocol/S8-Inputs.json').read_text())['publisher_metadata_sha256']
    P.mkdir(parents=True,exist_ok=True)
    assert len(set(visits))==len(visits) and set(visits)<=set(range(5,12))
    files=src.file_sources()
    names=[]
    for v in visits:
        group=sorted([k for k in files if src.source_key(k)[1]==v],key=src.source_key)
        assert len(group)==(62 if v<=7 else 41)
        assert all(src.source_key(k)[0] in range(1,63) for k in group)
        if v>7:
            assert all(k.replace(f'_Session_{v}.','_Session_8.') in files for k in group)
        names.extend(group)
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=3) as pool:
        records=[]
        for i,d in enumerate(pool.map(fetch,names),1):
            records.append(d)
            if i%10==0 or i==len(names):
                print(i,'/',len(names),'matched',sum(x['verified'] for x in records),'wall',round(time.monotonic()-start,1),flush=True)
            if i==3 and not any(x['verified'] for x in records):
                raise RuntimeError('initial transfers failed')
    (P/('receipt-'+'-'.join(map(str,visits))+'.json')).write_text(json.dumps(records,indent=2))
    if not all(x['verified'] for x in records):raise SystemExit(1)
if __name__=='__main__':
    main([int(x) for x in sys.argv[1:]])
