"""Verify NEMAR against OpenNeuro DataLad tag 1.0.0.
Only retain the published non-adherence indicator from the roster for analysis.
"""
from pathlib import Path
import sys,json,hashlib,io,tarfile,re
import pandas as pd
from event_designs import ROOT,fetch
def blob(x):
    return hashlib.sha1(b'blob '+str(len(x)).encode()+b'\0'+x).hexdigest()
def check(base):
    p=base/'research/cmt';p.mkdir(exist_ok=True,parents=True)
    url='https://api.github.com/repos/OpenNeuroDatasets/ds009152/'
    tree=json.loads(fetch(url+'git/trees/1.0.0?recursive=1',p/'tree.json'))
    tags=json.loads(fetch(url+'tags',p/'tags.json'))
    assert not tree['truncated'] and next(t['commit']['sha']for t in tags if t['name']=='1.0.0')==tree['sha']
    b=fetch('https://codeload.github.com/OpenNeuroDatasets/ds009152/tar.gz/refs/tags/1.0.0',p/'pointers.tar.gz')
    lookup={q['path']:q for q in tree['tree']}
    source=pd.read_csv(ROOT/'catalog/source_CMT_motion.csv')
    results=[];pairs=[]
    with tarfile.open(fileobj=io.BytesIO(b),mode='r:gz')as a:
        items={x.name.split('/',1)[1]:x for x in a if '/'in x.name and (x.isfile() or x.issym())}
        for x in source.itertuples():
            f=x.file
            if f not in items or f in ['dataset_description.json','README.md']:continue
            r=items[f]
            v=r.linkname.encode() if r.issym() else a.extractfile(r).read()
            assert blob(v)==lookup[f]['sha']
            if r.issym():
                link=re.fullmatch(r'SHA256E?-s(\d+)--([0-9a-f]{64})(?:\..*)?',Path(r.linkname).name)
                assert link
                ident='sha256:'+link[2];size=int(link[1])
            else:ident='gitblob:'+blob(v);size=len(v)
            key=f.split('_')[-1] if f.endswith(('.edf','.tsv','.csv'))else 'metadata'
            assert size==x.bytes
            if key=='eeg.edf':
                pairs.append(dict(file=f,bytes=size,sha256=ident.split(':')[1],clean_sha256=x.identity.split(':')[1]))
            results.append(dict(kind=key,whole_file_identical=ident==x.identity,bytes=x.bytes))
        roster=a.extractfile(items['participants.tsv']).read()
        assert blob(roster)==lookup['participants.tsv']['sha']
        r=pd.read_csv(io.BytesIO(roster),sep='\t',usecols=['participant_id','Notes'])
        q=r.Notes.eq('Did not adhere to task instructions')
        assert q.sum()==1 and r.Notes.notna().sum()==1 and len(r)==34
        r=r[['participant_id']].assign(adherent=~q)
        r.to_csv(p/'analytic_cohort.csv',index=False)
    df=pd.DataFrame(results)
    h=df.groupby('kind').agg(n=('bytes','size'),whole_file_identical=('whole_file_identical','sum'),size=('bytes','sum'))
    out=ROOT/'results/S250';out.mkdir(exist_ok=True);h.to_csv(out/'identity.csv')
    assert h.loc['beh.tsv','whole_file_identical']==h.loc['samples.csv','whole_file_identical']==306
    assert h.loc['eeg.edf','whole_file_identical']==0 and len(pairs)==40
    assert df[df.kind!='eeg.edf'].whole_file_identical.all()
    m=json.loads((base/'research/nemar/kinematics/on009152/manifest.json').read_bytes())
    r=next(z for z in m if z['path']=='.nemar/corrections.jsonl')
    payload=fetch(r['url'],p/'correction.jsonl')
    assert blob(payload)==r['checksum'] and len(payload)==r['size']
    correction=json.loads(payload)
    assert correction['action']=='import-scrubbed' and correction['counts']['headers_scrubbed']==40
    assert correction['verification']=='scanner-clean+payload-identical'
    pd.DataFrame(pairs).to_csv(ROOT/'catalog/CMT_edf_ids.csv',index=False)
    x=dict(dataset='OpenNeuro ds009152',release='1.0.0',tag_sha=tree['sha'],
            archive_sha256=hashlib.sha256(b).hexdigest(),participants_sha256=hashlib.sha256(roster).hexdigest(),
            study_doi='10.64898/2026.12.09.772596',source_doi='10.18112/openneuro.ds009152.v1.0.0',
            correction_log=r['url'],provider_claim=correction['verification'],analysis_flag='Notes',people=34,primary=int((~q).sum()))
    (ROOT/'catalog/CMT_upstream.json').write_text(json.dumps(x,indent=1)+'\n')
    print(h.to_string())
if __name__=='__main__':check(Path(sys.argv[1]))
