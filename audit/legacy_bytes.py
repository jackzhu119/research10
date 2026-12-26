"""Crosswalk old Drive bytes and the verified multi-volume Drive snapshot.

A provider digest of a large old object is not a download. An identical
byte interval in an independently verified source permits a content match
without representing the old object as directly downloaded. Keep distinct
keys, source paths, object contents and reused map entries separate.
"""
from collections import defaultdict,Counter
from pathlib import Path
from itertools import accumulate
import csv,json,zipfile,hashlib,sys,re,io
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
M=2**20
def pieces():
    out=[]
    for r in csv.DictReader((ROOT/'catalog/files.csv').open()):
        path=Path(r['relative_path']).name
        a=re.fullmatch(r'Schirrmeister-HGD-(\d+)-(train|test)\.edf\.part(\d+)(-of-\d+)?',path)
        b=re.fullmatch(r'Schirrmeister-HGD-Hand-History-Heldout-14-14-(Test|Train)-14-EDF-Part-(\d+)\.bin',path)
        c=re.fullmatch(r'Brandl-PP(\d+)-Native-(\d+)\.bin',path)
        if not (a or b or c):continue
        if c:
            who,j=map(int,c.groups())
            k=f'BrandlRaw-{(who+1)//2:02}';file=f'Brandl-{who:02}/sourcedata/pp{who}.mat'
            size=(32 if who==1 else 96)*M
        else:
            if a:who,s,j=int(a[1]),a[2],int(a[3])
            else:who,s,j=14,b[1].lower(),int(b[2])
            k=f'HGD-{who:02}';file=f'{k}/{s}/{who}.edf'
            size=(64 if who==1 else 96)*M
        out.append(dict(key=r['key'],sha256=r['sha256'],length=int(r['provider_bytes']),
                   source=file,code=k,index=j,offset=size*(j-1)))
    return out

def hfile(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def boundaries(key,source,size,rows):
    rows=sorted(rows,key=lambda r:r['index'])
    assert len(set(r['index']for r in rows))==len(rows)
    if sum(r['length']for r in rows)==size and [r['index']for r in rows]==list(range(1,len(rows)+1)):
        for row,p in zip(rows,accumulate([0]+[r['length']for r in rows])):row['offset']=p
    assert all(r['offset']+r['length']<=size for r in rows),(key,size)
    return rows

def compare(base,index,code):
    rows=[r for r in pieces()if r['code']==code]
    assert rows
    records=pd.read_csv(index.open('sources.csv'))
    records=records[records.code==code].drop_duplicates('source')
    results=[]
    for path in sorted(set(x['source']for x in rows)):
        head=records[records.source==path]
        assert len(head)==1
        path_on_disk=base/path
        assert path_on_disk.resolve().is_relative_to(base.resolve()) and path_on_disk.is_file()
        assert int(head.bytes.iloc[0])==path_on_disk.stat().st_size and head.sha256.iloc[0]==hfile(path_on_disk)
        keep=boundaries(code,path,int(head.bytes.iloc[0]),[r for r in rows if r['source']==path])
        with path_on_disk.open('rb')as f:
            for row in keep:
                f.seek(row['offset'])
                b=f.read(row['length'])
                assert len(b)==row['length']
                results.append(dict(key=row['key'],code=code,offset=row['offset'],length=row['length'],
                   whole_sha256=head.sha256.iloc[0],old_sha256=row['sha256'],
                   interval_equal=int(hashlib.sha256(b).hexdigest()==row['sha256'])))
    out=ROOT/'catalog'/'interval_checks'
    out.mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(out/(code+'.csv'),index=False)
    print(code,len(results),sum(r['interval_equal']for r in results),sum(r['length']for r in results))

def summarize(index):
    with index.open('collections.csv')as f:vol=pd.read_csv(f)
    assert (vol.full_download_hashes==vol.volumes).all()
    records=pd.read_csv(index.open('sources.csv')).drop_duplicates(['code','source'])
    downloaded=set(zip(records.sha256,records.bytes))
    old=pd.read_csv(ROOT/'catalog/files.csv')
    direct=pd.read_csv(ROOT/'catalog/readback.csv')
    reused=pd.read_csv(index.open('existing.csv'))
    pieces={};split=ROOT/'catalog/interval_checks'
    for f in sorted(split.glob('*.csv')):
        for r in pd.read_csv(f).itertuples():
            assert r.key not in pieces
            assert r.whole_sha256 in set(records.loc[records.code==r.code,'sha256'])
            pieces[r.key]=r
    assert old.key.nunique()==len(old)==2144 and reused.drive_key.isin(old.key).all()
    assert len(direct)==direct.key.nunique()
    assert direct.set_index('key').sha256.eq(old.set_index('key').sha256.loc[direct.key]).all()
    rows=[]
    for v in old.itertuples():
        direct_flag=int(v.key in set(direct.key))
        source_flag=int((v.sha256,v.provider_bytes) in downloaded)
        segment=pieces.get(v.key)
        if segment:assert v.sha256==segment.old_sha256 and v.provider_bytes==segment.length
        interval=int(segment is not None and segment.interval_equal)
        status=('native_export' if v.hash_basis!='binary'else 'old_direct' if direct_flag else
                'other_verified_whole' if source_flag else 'other_verified_interval' if interval else 'provider_metadata')
        use=reused[reused.drive_key==v.key]
        if len(use):assert (use.sha256==v.sha256).all()and (use.bytes==v.provider_bytes).all()
        rows.append(dict(key=v.key,bytes=v.provider_bytes,direct=direct_flag,
                    verified_whole=source_flag,verified_interval=interval,reference_rows=len(use),status=status))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'catalog/drive_legacy_crosswalk.csv',index=False)
    tab=df.groupby('status').agg(objects=('key','size'),bytes=('bytes','sum'),
                     reference_rows=('reference_rows','sum'),unique_references=('reference_rows',lambda x:sum(x>0)))
    assert df.bytes.sum()==90348338744 and df.reference_rows.sum()==len(reused)
    tab.to_csv(ROOT/'catalog/drive_legacy_summary.csv')
    print(tab.to_string())
    print('reference rows vs distinct legacy keys',len(reused),reused.drive_key.nunique())

if __name__=='__main__':
    folder=Path(sys.argv[1])
    with zipfile.ZipFile(sys.argv[2])as index:
        if sys.argv[3]=='summary':summarize(index)
        else:compare(folder,index,sys.argv[3])
