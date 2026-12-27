"""Verify the actual distributed BCIAUT trials. Source zip never extracted to disk."""
import sys,hashlib,zipfile
from io import BytesIO
import numpy as np
import pandas as pd
from scipy.io import loadmat
from bciaut_source import OUT,META,ZIP,manifest,checked
from bciaut_reference import resolve,DOI,FOLDER
from epoch_reference import complete,features,preserve
from clinical_sources import rows,gitid
from rotation_decomposition import save
from first_order import BASE,ROOT,tab
from typing_packets import digest

VIEWS=BASE/'s550views'
KEYS=OUT/'reference'
CHANNELS=['C3','Cz','C4','CPz','P3','Pz','P4','POz']


def name(p,v):
    return f'{(p-1)*7+v-1:03d}.npz'


def source(p,v,phase):
    i=0 if phase=='train'else 1
    path=META/f'sub-{p}/ses-{v-1}/eeg'
    pre=f'sub-{p}_ses-{v-1}_task-p300_run-{i}_'
    e=pd.read_csv(path/(pre+'events.tsv'),sep='\t')
    ch=pd.read_csv(path/(pre+'channels.tsv'),sep='\t')
    assert ch.name.tolist()==CHANNELS and (ch.sampling_frequency==250).all()
    np.testing.assert_array_equal(e.value==2,e.trial_type=='Target')
    return e


def member(z,p,v,phase):
    path=f'SBJ{p:02d}/S{v:02d}/{phase.capitalize()}/'
    def text(f):
        return np.loadtxt(BytesIO(z.read(path+f+'.txt')),dtype=int,ndmin=1)
    k=int(text('runs_per_block')[0])if phase=='test'else 10
    b=50 if phase=='test'else 20
    code=text(phase+'Events')
    role=text(phase+'Targets')
    obj=text(phase+'Labels')
    n=8*k*b
    assert 3<=k<=10 and code.shape==role.shape==(n,)and obj.shape==(b,)
    assert np.isin(role,[0,1]).all() and np.isin(obj,np.arange(1,9)).all()
    perm=(np.sort(code.reshape(-1,8),axis=1)==np.arange(1,9)).all(1)
    block=np.repeat(np.arange(b),8*k)
    y=role==1
    agrees=(code==obj[block])==y
    a=source(p,v,phase)
    assert len(a)==n
    bids=(a.value.to_numpy()==2)==y
    key=phase+'Data'
    x=loadmat(BytesIO(z.read(path+key+'.mat')))[key]
    assert x.shape[0]==8 and x.shape[2]==n and x.shape[1]>=300
    x=np.ascontiguousarray(x.transpose(2,1,0))
    assert np.isfinite(x).all()
    clocks,lag,counts=complete(x[:,:,[0,1,2,3,4,6,7]],block)
    xp=x[:,:,5].copy()
    u=features(x)
    seed=[550,p,v,int(phase=='test')]
    alt=preserve(x,seed)
    np.testing.assert_array_equal(alt[:,:,5],preserve(xp,seed))
    u2=features(alt)
    err=np.max(np.abs(u-u2))
    np.testing.assert_allclose(u,u2,rtol=1.e-12,atol=1.e-11)
    delta=np.diff(a['sample'].to_numpy())
    rec=dict(part='pilot'if p==1 else 'held',person=p,visit=v,phase=phase,K=k,blocks=b,runs=b*k,events=n,
         correct_roles=int(agrees.sum()),bids_aligned=int(bids.sum()),permutations=int(perm.sum()),
         single_target=int(np.sum(y.reshape(-1,8).sum(1)==1)),width=x.shape[1],
         channels=x.shape[2],values=x.size,precision_count=np.sum(x.astype(np.float32)==x),
         min_bids=delta.min(),max_bids=delta.max(),bids_marker0=int(a['sample'].iloc[0]),max_bin_error=err,**counts)
    keys=dict(y=y,block=block,clock=clocks,lag=lag,object=obj-1,flash=code-1)
    waves=dict(pz=xp,x=u,control=u2)
    return rec,keys,waves


def prepare(p):
    row=manifest()[p-1];file=ZIP/row['file']
    sha=checked(file,row)
    records=[]
    with zipfile.ZipFile(file)as z:
        members=[r for r in z.infolist()if not r.is_dir()]
        if len({q.filename for q in members})!=len(members):raise ValueError('duplicate members')
        for v in range(1,8):
            keys={};waves={}
            for phase in ['train','test']:
                r,k,w=member(z,p,v,phase)
                records.append(r)
                keys.update({phase+'_'+f:q for f,q in k.items()})
                waves.update({phase+'_'+f:q for f,q in w.items()})
            f=name(p,v)
            save(VIEWS/f,**waves)
            save(KEYS/f,**keys)
    d=pd.DataFrame(records)
    d.to_csv(OUT/f'audit-{p:02d}.csv',index=False)
    pd.DataFrame([dict(person=p,bytes=row['bytes'],sha256=sha,files=len(members),payload=sum(q.file_size for q in members))]).to_csv(
        OUT/f'zip-{p:02d}.csv',index=False)
    print('parsed',p,len(d),d.events.sum(),d.width.unique(),d.unique_internal.sum(),d.internal.sum(),
          d.events.sum()-d.bids_aligned.sum(),d.unequal_scalars.sum(),d.max_bin_error.max(),flush=True)
    return d


def summary():
    meta=resolve()
    from xml.etree import ElementTree as ET
    for f in ['methods.xml','publisher.xml']:
        xml=ET.parse(FOLDER/f)
        s=' '.join(''.join(a.itertext())for a in xml.findall('.//body//p'))
        for term in ('300 data samples','runs_per_block.txt','50 blocks','7 identical training sessions',
               'P3, Pz, P4','200 ms','target object detection accuracy'):
            if term not in s:raise ValueError(f+' '+term)
    pins=rows('nm000210')
    for r in pins:
        f=META/r['file']
        if f.is_file():
            assert r['identity']=='gitblob:'+gitid(f.read_bytes())
    assert len(list(META.rglob('*events.tsv')))==210
    raw=pd.concat([pd.read_csv(OUT/f'zip-{p:02d}.csv')for p in range(1,16)])
    samples=pd.concat([pd.read_csv(OUT/f'audit-{p:02d}.csv')for p in range(1,16)])
    assert len(raw)==15 and len(samples)==210
    tab(550,'source',[dict(**meta,release='10.5281/zenodo.19005186',metadata_sha256_data=hashlib.sha256(
        (FOLDER/'release.json').read_bytes()).hexdigest(),derivative='10.82901/nemar.nm000210 v1.0.3',
        zips=len(raw),bytes=raw.bytes.sum(),members=raw.files.sum(),size=raw.payload.sum(),
        zip_digest=hashlib.sha256(''.join(raw.sha256).encode()).hexdigest())])
    add=['blocks','runs','events','correct_roles','bids_aligned','permutations','single_target','values','precision_count',
        'internal','unique_internal','ambiguous','missing','complete_epochs','boundaries','matched_boundaries',
        'composed_edges','composed_scalars','unequal_scalars']
    results=[]
    for (part,phase),d in samples.groupby(['part','phase']):
        lags=[]
        for r in d.itertuples():
            with np.load(KEYS/name(r.person,r.visit))as a:lags.append(a[phase+'_lag'])
        t=np.concatenate(lags);t=t[t>=1]
        results.append(dict(part=part,phase=phase,people=d.person.nunique(),visits=len(d),Kmin=d.K.min(),Kmax=d.K.max(),
                       width_min=d.width.min(),width_max=d.width.max(),article_width=300,bids_start_min=d.bids_marker0.min(),
                       bids_start_max=d.bids_marker0.max(),bids_step_min=d.min_bids.min(),bids_step_max=d.max_bids.max(),
                       lag_min=t.min(),lag_q25=np.quantile(t,.25),lag_median=np.median(t),lag_q75=np.quantile(t,.75),
                       lag_max=t.max(),max_bin_error=d.max_bin_error.max(),**d[add].sum().to_dict()))
    tab(550,'fidelity',results)
    rec=[dict(kind=k,**digest(list(path.glob('*.npz'))))for k,path in [('keys',KEYS),('signals',VIEWS)]]
    assert all(r['files']==105 for r in rec)
    tab(550,'seal',rec)
    print(pd.DataFrame(results)[['part','phase','events','width_min','width_max','missing','ambiguous','lag_median']])
    assert (samples.events==samples.correct_roles).all()
    # S550a. An anomalous run is never silently repaired. Verify full
    # observed counts and availability of first-rotation decisions instead.
    from observed_occurrences import occurrences
    qc=[]
    for r in samples.itertuples():
        with np.load(KEYS/name(r.person,r.visit))as key:
            code=key[r.phase+'_flash'].reshape(r.blocks,r.K,8)
        chosen=occurrences(code)
        complete=(np.sort(code,axis=2)==np.arange(8)).all(2)
        nominal=np.argsort(code,axis=2)+8*np.arange(r.blocks*r.K).reshape(r.blocks,r.K,1)
        ok=complete.all(1)
        np.testing.assert_array_equal(nominal[ok],chosen.transpose(0,2,1)[ok])
        qc.append(dict(part=r.part,phase=r.phase,blocks=r.blocks,first=complete[:,0].sum(),
              balanced=len(chosen),regular=ok.sum(),nonpermutation=(~complete).sum()))
    tab(550,'support',pd.DataFrame(qc).groupby(['part','phase']).sum().reset_index())
    assert (samples.runs==samples.single_target).all()
    assert not samples.unequal_scalars.sum()


def check(*kinds):
    h=pd.read_csv(ROOT/'results/S550/seal.csv').set_index('kind')
    for k in kinds:
        assert k in ('keys','signals')
        sub=KEYS if k=='keys'else VIEWS
        assert digest(list(sub.glob('*.npz')))==h.loc[k].to_dict()


if __name__=='__main__':
    if len(sys.argv)==1:summary()
    else:
        for p in map(int,sys.argv[1:]):prepare(p)
