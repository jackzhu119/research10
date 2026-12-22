"""S189. Check publisher source arrays against MATLAB/TSV task events and secondary EDF."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import zipfile,json,io,re,hashlib,sys
import numpy as np
import pandas as pd
from scipy.io import loadmat
from fine_identity import key,signal
from external_sources import ROOT,save,retrieve
from multisite_source import sha

def extra(base):
    db=json.loads((base/'designs/Yang/source.json').read_text())
    rows=[]
    for t in db['files']:
        if t['name'] in ['code.zip','task-motor-imagery_eeg.json','task-motor-imagery_channels.tsv']:
            r=retrieve((base,dict(dataset='Fine-code',file=t['name'],bytes=t['size'],url=t['download_url'],
                           identity='md5:'+t['computed_md5'],reference=db['doi'])))
            rows.append(r)
    f=ROOT/'catalog/source_Fine_code.csv'
    if f.exists():pd.testing.assert_frame_equal(pd.DataFrame(rows),pd.read_csv(f))
    else:save(f,rows)

def checkfile(base,kind):
    f=base/('Fine-'+kind)/(kind+'.zip')
    a=pd.read_csv(ROOT/f'catalog/source_Fine_{kind}.csv').iloc[0]
    assert f.stat().st_size==a.bytes and sha(f)==a.sha256
    return f

def native(z,name):
    a=loadmat(io.BytesIO(z.read(name)),simplify_cells=True)['data_comp2']
    s=loadmat(io.BytesIO(z.read(name.replace('-eeg.mat','-eeg-stimevent.mat'))),simplify_cells=True)
    e=s.get('stimevent',s)
    y=np.asarray(e['stimnum'])[:,0];o=np.asarray(e['toc'])[:,0]
    y=y[y!=0];o=o[o!=0]
    if not ((y==y.astype(int)).all() and len(y)==len(o)==20 and set(y)=={1,2,3,4}
            and (np.diff(o)>0).all() and a.ndim==2 and a.shape[1]==32):raise ValueError('Unexpected shape')
    return a,e,y.astype(int)-1,o

def keys(z):
    files=sorted(s for s in z.namelist() if s.endswith('-eeg.mat'))
    assert len(files)==240
    for s in files:
        link=s.replace('sourcedata/','edffile/').replace('.mat','.edf')
        p,r,m=key(link)
        yield p,r,m,s,link

def compare(a,b):
    """Zero shift, affine channelwise comparison; no offset search."""
    n=min(len(a),len(b))
    def normalized(x):
        y=x[:n].astype(float);y-=y.mean(0)
        return y/np.linalg.norm(y,axis=0)
    return (normalized(a)*normalized(b)).sum(0)

def eeg(data):
    length,ch,valid=signal(data)
    x=np.frombuffer(data,'<i2',offset=8448).reshape(length,32,500).transpose(0,2,1).reshape(-1,32)
    return x,ch,valid

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def run(base,log,dest):
    extra(base)
    for f in [log,dest]:f.mkdir(parents=True,exist_ok=True)
    rows=[];epochs=[];slices=[];duplicate=[];cases={}
    raw=checkfile(base,'sourcedata');secondary=checkfile(base,'edffile')
    with zipfile.ZipFile(raw) as z,zipfile.ZipFile(secondary) as ed,zipfile.ZipFile(base/'designs/Yang/soucedata_events.zip') as ev:
        for p,r,mode,name,link in keys(z):
            q,e,y,o=native(z,name)
            d,ch,valid=eeg(ed.read(link))
            fs=int(e['Fs']);t=(o*fs).astype(int)
            assert fs==500
            csv=f'soucedata_events/sub-{p:02}/Sub{p:02}-{r:02}-AOBCI-eeg-stimevent.tsv'
            hand=pd.read_csv(io.BytesIO(ev.read(csv)),sep='\t').query('stim_file=="stim2"')
            lo=t[0];hi=len(q)-t[-1]-3*fs
            starts=(hand.onset.to_numpy()*.001)
            errors=abs(starts-o)
            finite=np.isfinite(q)
            c=compare(q,d)
            marked=(p==10 or (p==9 and r==8))
            if marked:
                duplicate.append(dict(person=p,run=r,median=np.nanmedian(c),smallest=np.nanmin(c),largest=np.nanmax(c),
                                     same_length=len(q)==len(d),missing=int((~finite).sum())))
            features=tuple(np.asarray(e['fps']).ravel().astype(float))
            key_fields=dict(person=p,run=r,mode=mode)
            rows.append(dict(**key_fields,samples=len(q),source=name,clock_fs=fs,lead=lo,tail=hi,
                stim_mode=e.get('stimMode',-1),fps=' '.join(map(str,features)),algorithm=e.get('algorithm',-1),
                payload=digest(q),nonfinite=int((~finite).sum()),contaminated=marked,median_r=np.nanmedian(c),
                minimum_r=np.nanmin(c),maximum_r=np.nanmax(c),length_diff=len(d)-len(q),valid_channels=valid,
                label_diff=(y!=hand.action.to_numpy()-1).sum(),onset_peak=errors.max(),
                index_diff=np.count_nonzero(t!=(starts*fs).astype(int)),
                overlap=(np.diff(t)<3*fs).sum(),empty_epochs=sum(i+3*fs>len(q) for i in t)))
            for j,i in enumerate(t):epochs.append(dict(**key_fields,trial=j,hash=digest(q[i:i+3*fs])))
            for j in range(0,len(q)-fs+1,fs):
                slices.append(dict(**key_fields,second=j//fs,hash=digest(q[j:j+fs])))
            if r==1:print('read',p,flush=True) if p%10==0 else None
    rec=pd.DataFrame(rows)
    table=pd.DataFrame(epochs);sec=pd.DataFrame(slices)
    assert len(rec)==240 and not rec.duplicated(['person','run']).any()
    for k,h in [('native',rec),('epochs',table),('seconds',sec),('witness',pd.DataFrame(duplicate))]:
        h.to_csv(log/f'{k}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    stats=dict(records=len(rec),unique_raw=rec.payload.nunique(),epochs=len(table),unique_epochs=table.hash.nunique(),
        seconds=len(sec),unique_seconds=sec.hash.nunique(),people=rec.person.nunique(),lead_min=rec.lead.min(),
        tail_min=rec['tail'].min(),sample_rate=rec.clock_fs.min(),nonfinite=rec.nonfinite.sum(),
        action_mismatch=rec.label_diff.sum(),time_error_s=rec.onset_peak.max(),sample_mismatch=rec.index_diff.sum(),
        overlaps=rec.overlap.sum(),unsupported=rec.empty_epochs.sum(),frequency_patterns=rec.fps.nunique())
    pd.DataFrame([stats]).to_csv(dest/'native.csv',index=False);print(stats)
    comp=rec.groupby('contaminated').agg(records=('person','size'),distinct=('payload','nunique'),
        min_samples=('samples','min'),max_samples=('samples','max'),min_channel=('minimum_r','min'),
        r_min=('median_r','min'),r_median=('median_r','median'),r_max=('median_r','max'),
        longer_than_edf=('length_diff',lambda x:sum(x<0)),matches_duration=('length_diff',lambda x:sum((x>=0)&(x<500))))
    comp.to_csv(dest/'format.csv');print(comp.to_string())
    rec.groupby(['mode','stim_mode','fps']).agg(runs=('samples','size'),people=('person','nunique')).to_csv(dest/'challenge.csv')
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
