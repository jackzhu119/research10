"""Check label-bearing files against the OpenNeuro tag, independent of mirror."""
import hashlib,sys,json,tarfile,zipfile,re,io
from pathlib import Path
import pandas as pd
from openpyxl import load_workbook
from event_designs import ROOT

def pin(data):
    raw=json.loads((data/'original.json').read_text())
    tag=json.loads((data/'snapshot.json').read_text())
    assert not raw['truncated'] and raw['sha']==next(t['commit']['sha']for t in tag if t['name']=='1.0.0')
    meta={t['path']:t for t in raw['tree']}
    tree=json.loads((data/'tree.json').read_text())
    assert not tree['truncated']
    refs={t['path']:t for t in tree['tree']}
    for x in pd.read_csv(ROOT/'catalog/iackd_code.csv').itertuples():assert refs[x.path]['sha']==x.blob
    dst=ROOT/'results/S230';dst.mkdir(exist_ok=True)
    src=pd.concat([pd.read_csv(ROOT/'catalog'/('source_IACKD_'+k+'.csv'))for k in ('phase','behavior','prepare')])
    receipts=[]
    with tarfile.open(data/'pointers.tar.gz')as f:
        records={t.name.split('/',1)[1]:t for t in f if '/' in t.name and (t.isfile() or t.issym())}
        for x in src.itertuples():
            title=x.file
            if not title.startswith(('sub-','derivatives/')) and title!='task-ihc_events.json':continue
            m=records[title]
            payload=m.linkname.encode() if m.issym() else f.extractfile(m).read()
            got=hashlib.sha1(b'blob '+str(len(payload)).encode()+b'\0'+payload).hexdigest()
            assert got==meta[title]['sha']
            if m.issym():
                v=re.fullmatch(r'SHA256E?-s(\d+)--([0-9a-f]{64})(?:\..*)?',Path(m.linkname).name)
                assert v
                ident='sha256:'+v[2];size=int(v[1])
            else:ident='gitblob:'+got;size=len(payload)
            receipts.append(dict(kind=title.split('_')[-1] if title.endswith('.tsv')else Path(title).suffix[1:],
                     link=m.issym(),match=x.identity==ident and x.bytes==size,size=x.bytes))
    q=pd.DataFrame(receipts)
    summary=q.groupby(['kind','link']).agg(files=('size','size'),verified=('match','sum'),bytes=('size','sum'))
    assert q.match.all() and len(q)==1596
    summary.to_csv(dst/'release.csv')
    print(summary.to_string())
    raw_zip=(data/'schedule.zip').read_bytes()
    assert hashlib.sha1(b'blob '+str(len(raw_zip)).encode()+b'\0'+raw_zip).hexdigest()==refs['psychopy_IACKD.zip']['sha']
    with zipfile.ZipFile(io.BytesIO(raw_zip))as z:
        assert z.testzip() is None
        folder='psychopy_IACKD/'
        wb=load_workbook(io.BytesIO(z.read(folder+'loopTemplate1.xlsx')),read_only=True,data_only=True)
        header,*v=list(wb.active.values)
        t=pd.DataFrame(v,columns=header)
        t['rect_color']=t.rect_color.str.strip(chr(34))
        t['order']=range(1,5)
        for key in ['move_direct','colorball']:t[key]=t[key].str.strip('"')
        t.to_csv(dst/'template.csv',index=False)
        for key in ('ball_follow.py','ball_follow_lastrun.py'):
            text=z.read(folder+key).decode('utf-8-sig')
            assert "TrialHandler(nReps=3.0, method='random'" in text
            assert "importConditions('loopTemplate1.xlsx')" in text
        assert 'XRANGE_MM = 200' in text and 'PIX_PER_MM = 1920 / (2*XRANGE_MM)' in text
        assert 'direction = 1 if color_index == 0 else -1' in text and 'delta_x = direction * move_x' in text
    # Configurations are not acquisition records. The sample script and behavior
    # differ in nReps, direction multiplier, and order. Do not infer intent.
    meta=dict(openneuro='OpenNeuroDatasets/ds006840',tag='1.0.0',release=raw['sha'],task='Boketto1/IACKD',
        tree=tree['sha'],archive='psychopy_IACKD.zip',git_blob=refs['psychopy_IACKD.zip']['sha'],
        repetitions=3,method='random',pixels_per_mm=4.8,zero_color_multiplier=1,one_color_multiplier=-1,
        date='2026-12-22',description='Public example configuration. Acquisition settings cannot be inferred from this example.')
    (ROOT/'catalog/iackd_provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':pin(Path(sys.argv[1])/'research/iackd')
