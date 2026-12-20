"""S99. Validate archived clocks. Only aggregate metadata leave the local cache."""
from pathlib import Path
import sys,os,struct,json,tempfile
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.io import loadmat
from external_eeg import meta
from public_files import ROOT,download

GROUPS=('MM','MC','CM')

def decode_group(ref,workspace):
    """Restricted MCOS scalar string layout in Kim v5 MATLAB level 5.
    Require a single uint64 string vector of length 2 in the entire workspace.
    No MATLAB code evaluation or opaque deserialization.
    """
    assert ref.shape==(1,) and tuple(ref.dtype.names)==('s0','s1','s2','arr')
    a=ref[0];assert (a['s0'],a['s1'],a['s2'])==(b'',b'MCOS',b'string')
    np.testing.assert_array_equal(a['arr'],[3707764736,2,1,1,1,1])
    d=workspace.tobytes();assert d[:8]==b'\0\1IM\0\0\0\0'
    # miMATRIX(mxUINT64), shape 1 x 6. Last uint64 packs two UTF-16LE characters.
    pre=struct.pack('<14I5Q',14,96,6,8,15,0,5,8,1,6,1,0,13,48,1,2,1,1,2)
    assert d.count(pre)==1
    i=d.index(pre)+len(pre)
    assert d[i+4:i+8]==bytes(4)
    z=d[i:i+4].decode('utf-16-le')
    if z not in GROUPS:raise ValueError('unknown group encoding')
    return z

def overlap(x,y):
    """Number of identical samples across all channels, 0 for no 40 ms multiple."""
    assert x.shape[0]==y.shape[0]==62
    if x[:,-1000:].tobytes()==y[:,:1000].tobytes():return 1000
    k=np.flatnonzero(x[0]==y[0,0])
    return max((x.shape[1]-i for i in k if (x.shape[1]-i)%40==0 and
               x[: ,i:].tobytes()==y[:,:x.shape[1]-i].tobytes()),default=0)

def process(job):
    base,cache,pilot,info,rec=job
    name=info['name']
    assert (name,info['size'],info['md5'])==(rec.source,rec.bytes,rec.md5)
    id=Path(name).stem
    target=cache/(id+'.json')
    if target.exists():
        out=json.loads(target.read_text())
        assert out['sha256']==rec.sha256
        return out
    with tempfile.TemporaryDirectory(dir=pilot) as temp:
        f,h=download(pilot if (pilot/name).is_file() else Path(temp),info)
        assert h==rec.sha256
        q=loadmat(f,struct_as_record=False,squeeze_me=True)
    b=q['BCI'];p=rec.person;v=rec.visit
    assert int(b.metadata.SubjectNumber)==p and int(b.metadata.Session)==v
    assert b.srate==1000 and len(b.data)==len(b.TrialData)==rec.n
    group=decode_group(b.metadata.Group,q['__function_workspace__'])
    with np.load(base/'kim'/(id+'.npz')) as src:
        a={k:src[k] for k in ('duration','run','slot','phase','axis','command','edge')}
    links=[];within=shared=cross=0
    for i,(t,x) in enumerate(zip(b.TrialData,b.data,strict=True)):
        d=int(a['duration'][i])
        assert abs(1000*t.trialLength-d)<1e-7 and x.shape==(62,d+5000) and d%40==0
        assert (t.runNumber,t.trialNumber,t.prePostIntervention,t.taskParadigm)==tuple(a[k][i] for k in ('run','slot','phase','axis'))
        y=int(t.targetNum)
        assert (y,{'hit':y,'miss':3-y,'invalid':0}[t.result])==(a['command'][i],a['edge'][i])
        if i==0:continue
        inside=all(a[k][i-1]==a[k][i] for k in ('phase','run'))
        duration=int(overlap(b.data[i-1],x))
        within+=int(inside);shared+=int(inside and duration==1000);cross+=int(not inside and duration==1000)
        if duration!=(1000 if inside else 0):links.append(dict(index=i,samples=duration,inside=inside))
    assert (within,shared,cross)==(rec.within,rec.shared_within,rec.shared_across)
    out=dict(person=p,visit=v,group=group,n=rec.n,bytes=rec.bytes,sha256=h,allowed=rec.allowed,
             within=within,shared=shared,across=rec.n-1-within,shared_across=cross,exceptions=links)
    tmp=target.with_suffix('.partial')
    tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.chmod(0o600);tmp.replace(target)
    return out

def read(base):
    return pd.DataFrame([json.loads(f.read_text()) for f in sorted((base/'kimQC').glob('S*_Session*.json'))])

def aggregate(a):
    assert len(a)==71 and not a.duplicated(['person','visit']).any()
    assert a.groupby('person').group.nunique().eq(1).all()
    z=a[a.allowed].copy()
    print(z.groupby(['visit','group']).size())
    print(z.groupby('visit')[['n','within','shared','across','shared_across']].sum())
    z['gaps']=z.within-z.shared
    g=a.groupby(['visit','allowed']).agg(files=('person','size'),size=('bytes','sum'),
             trials=('n','sum'),within=('within','sum'),shared=('shared','sum'),across=('across','sum'),
             shared_across=('shared_across','sum')).reset_index()
    labels=z.groupby(['visit','group']).agg(files=('person','size'),trials=('n','sum')).reset_index()
    return g,labels
def run(base,pilot,dest,n_workers=3):
    cache=base/'kimQC';cache.mkdir(mode=0o700,parents=True,exist_ok=True)
    pilot.mkdir(parents=True,exist_ok=True)
    info={r['name']:r for r in meta('kim_v5') if r['name'].endswith('.mat')}
    a=pd.read_csv(ROOT/'results/S31/source/kim.csv')
    assert len(info)==len(a)==71 and set(info)==set(a.source)
    jobs=[(base,cache,pilot,info[r["source"]],SimpleNamespace(**r)) for r in a.to_dict("records")]
    with ProcessPoolExecutor(n_workers) as pool:
        for k,out in enumerate(pool.map(process,jobs),1):
            if k%10==0:print('verified',k,flush=True)
    g,l=aggregate(read(base))
    dest.mkdir(exist_ok=True,parents=True)
    g.to_csv(dest/'links.csv',index=False);l.to_csv(dest/'groups.csv',index=False)
    audit(base,dest)

def lookup(base):
    from xml.etree import ElementTree as E
    from zipfile import ZipFile
    x=next(x for x in meta('kim_v5') if x['name']=='IntervalData.xlsx')
    path,digest=download(base/'kimQC',x)
    assert digest=='2b6489738642ce44fb22ec5c26f96bc9626916af4bd02fddf4d424c8b52de94e'
    with ZipFile(path) as z:
        labels=[x.text for x in E.fromstring(z.read('xl/sharedStrings.xml')).findall('.//{*}t')]
        out=[]
        for r in E.fromstring(z.read('xl/worksheets/sheet1.xml')).findall('.//{*}row'):
            d={}
            for c in r:
                v=c.findtext('{*}v')
                if v:d[c.get('r')[0]]=labels[int(v)] if c.get('t')=='s' else v
            out.append(d)
    assert out[0]['A']=='Subject' and out[0]['B']=='Group'
    q=pd.DataFrame(out[1:])
    assert len(q)==37 and set(q.A.astype(int))==set(range(1,38)) and set(q.B)==set(GROUPS)
    return pd.DataFrame(dict(person=q.A.astype(int),sheet=q.B))

def audit(base,dest):
    t=read(base).merge(lookup(base),validate='many_to_one')
    labels=t.drop_duplicates('person').groupby(['group','sheet']).size().rename('people').reset_index()
    labels.to_csv(dest/'group_crosscheck.csv',index=False)
    rows=[]
    for r in t[t.allowed].itertuples():
        with np.load(base/'kim'/f'S{r.person:02}_Session{r.visit}.npz') as a:
            dur=a['duration'];edge=a['edge'];run=a['run']
            exceptions={k['index']-1:k['samples'] for k in r.exceptions}
            assert len(exceptions)==len(r.exceptions) and all(k['inside'] for k in r.exceptions)
            for i in range(len(dur)):
                within=i<len(run)-1 and run[i]==run[i+1]
                share=exceptions.get(i,1000 if within else 0)
                rows.append(dict(inside=within,short_unresolved=bool(not edge[i] and dur[i]<6040),
                        shared_samples=share,ticks=dur[i]//40 if not edge[i] else -1,
                        exact_span=bool(dur[i]+1000-share==6040) if within and not edge[i] else None))
    z=pd.DataFrame(rows)
    g=z.groupby(['inside','short_unresolved','shared_samples','ticks'],dropna=False).agg(
        previous_trials=('inside','size'),inferred_span_6040=('exact_span',lambda v:v.sum(min_count=1))).reset_index()
    assert g.previous_trials.sum()==21000
    g.to_csv(dest/'overlap_clock.csv',index=False)

if __name__=='__main__':
    assert __debug__
    os.umask(0o077)
    run(*map(Path,sys.argv[1:4]))

