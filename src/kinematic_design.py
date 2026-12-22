"""S268. Measurement and task audit for Srisrisawang and Müller-Putz, BNCI 001-2025."""
from pathlib import Path
import json,sys,hashlib,re
import numpy as np,pandas as pd
from scipy.io import loadmat
from grip_native import ROOT
PINS=ROOT/'catalog/source_Kinematic_motion.csv'
DIRECTIONS=['up','down','left','right']
PAIRINGS=np.array([[2,1,4,3],[3,4,1,2],[4,3,2,1]])
NAMES=['12-34','13-24','14-23']
DUR={11:600,12:1200,21:200,22:400}
AUX=['x','y','vx','vy','validity','targetPosX','targetPoxY']

def verify_source(base):
    p=base/'research/s268/provenance.json'
    if not p.exists():
        import requests
        p.parent.mkdir(exist_ok=True,parents=True)
        r=requests.get('https://data.nemar.org/nm000162/v1.0.3/sourcedata/sourcedata_provenance.json',timeout=45)
        r.raise_for_status();p.write_bytes(r.content)
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='f7d6481eb2c0fa0312890ac1101aca3949df3c4e88d1067d6eaeaf074129ff43'
    t=json.loads(p.read_bytes());a=pd.read_csv(PINS).set_index('file')
    assert t['n_files']==len(t['files'])==40 and t['license']=='CC-BY-4.0'
    assert len(set(r['file']for r in t['files']))==40
    for u in t['files']:
        r=a.loc['sourcedata/'+u['file']]
        assert r.bytes==u['bytes'] and r.identity=='sha256:'+u['sha256']
    return a.reset_index()

def header(base,pid,variables):
    a=pd.read_csv(PINS)
    r=a[(a.dataset=='Kinematic-Headers')&a.file.str.startswith(f'sourcedata/p{pid:03}/')].iloc[0]
    f=base/'ms'/r.dataset/r.file
    with f.open('rb')as h:
        assert 'sha256:'+hashlib.file_digest(h,'sha256').hexdigest()==r.identity
    return loadmat(f,simplify_cells=True,variable_names=variables)

def parse(e,pid):
    """Use the native 1200/2200 starts and 1300/2300 stops, never a timeout-based split."""
    e=e.copy()
    e['type']=e.type.astype(str)
    assert (np.diff(e.latency)>=0).all()
    init=np.flatnonzero(e.type.isin(['1200','2200']))
    cond=np.flatnonzero(e.type.str.fullmatch('[12][12][1234]'))
    assert len(init)==len(cond)
    assert np.all((init<=cond)&(cond<np.r_[init[1:],len(e)]))
    assert np.sum(e.type=='1200')==480 and np.sum(e.type=='boundary')==9
    block=(e.type=='boundary').cumsum().to_numpy()[init]
    side=(e.type.to_numpy()[init]=='2200').astype(int)
    order=np.cumsum(side==0)-1
    np.testing.assert_array_equal(block,order//48)
    assert side[0]==0 and ((side[1:]+side[:-1])<=1).all()
    y=e.type.to_numpy()[cond].astype(int)
    times=e.latency.to_numpy()-1
    if np.any(times[init]!=times[init].astype(int)):raise ValueError('subsample cue')
    records=[]
    codes=e.type.to_numpy()
    for i,(l,r) in enumerate(zip(init,np.r_[init[1:],len(e)])):
        leg=side[i]
        stop=np.flatnonzero(codes[l:r]==str(1300+1000*leg))+l
        end=np.flatnonzero(np.isin(codes[l:r],[str(1400+1000*leg),str(1900+1000*leg)]))+l
        if len(stop)!=1 or len(end)!=1:raise ValueError((pid,i,len(stop),len(end),codes[l:r]))
        j,h=stop[0],end[0]
        assist=codes[j:h]
        correct=np.flatnonzero(np.isin(assist,['10000','-10000']))
        det=np.flatnonzero(np.isin(assist,list('1234')))
        start=int(times[l])
        records.append(dict(person=pid,block=block[i],scheduled=order[i],run=order[i]//16,slot=order[i]%16,
              inward=leg,code=y[i],condition=y[i]//10,dir=y[i]%10,fast=int(y[i]>=200),far=y[i]//10%10-1,
              sample=int(times[cond[i]]),cue=start,duration=e.duration.iloc[cond[i]],stop=int(times[j]),interval=int(times[j])-start,
              end=int(times[h]),timeout=codes[h].endswith('900'),feedback=int(assist[correct[-1]])//10000 if len(correct) else 0,
              detector=int(assist[det[-1]])if len(det)else 0,ndet=len(det),nfeed=len(correct)))
    return pd.DataFrame(records)

def bids_label(code):
    return '_'.join([DIRECTIONS[code%10-1],'fast'if code>=200 else 'slow','near'if code//10%10==1 else 'far'])

def native(base,pid,t):
    d=header(base,pid,['nbchan','data','pnts','srate','trials','event','urevent','chanlocs'])
    assert d['nbchan']==71 and d['trials']==1 and d['srate']==500
    f=t[t.dataset==f'Kinematic-{pid:03}'].iloc[0]
    assert Path(f.file).name==d['data'] and int(f.bytes)==4*71*d['pnts']
    root=base/'ms/Kinematic-Meta'/f'sub-{pid}'
    e=pd.DataFrame(d['event']);u=pd.DataFrame(d['urevent'])
    # .urevent uses a local sample origin in each constituent block.
    isb=e.type=='boundary'
    np.testing.assert_array_equal(e.type,u.type)
    offsets=np.r_[0.,e.loc[isb,'latency'].values-.5][isb.cumsum().values]
    np.testing.assert_array_equal(e.latency,np.where(isb,u.latency,u.latency+offsets))
    np.testing.assert_array_equal(e.loc[~isb,'duration'],u.loc[~isb,'duration'].astype(float))
    np.testing.assert_array_equal(e.loc[~isb,'urevent'].astype(int),1+np.flatnonzero(~isb))
    x=parse(e,pid)
    b=pd.read_csv(next(root.rglob('*events.tsv')),sep='\t')
    c=pd.read_csv(next(root.rglob('*channels.tsv')),sep='\t')
    names=[v['labels']for v in d['chanlocs']]
    types=[str(v['type'])for v in d['chanlocs']]
    assert types[:64]==['EOG']*4+['EEG']*60 and names[64:]==AUX
    assert len(set(names))==71
    labels=x.code.map(bids_label)
    np.testing.assert_array_equal(x['sample'],b['sample'])
    np.testing.assert_allclose(b.onset*500,x['sample'],atol=.0001,rtol=0.)
    np.testing.assert_array_equal(labels,b.trial_type)
    x['bids']=labels;x['bids_code']=b.value
    aux=c.name.isin(AUX)
    scalp=c.name.isin(names[4:64])
    info=dict(person=pid,blocks=x.block.nunique(),pnts=d['pnts'],events=len(e),native=len(x),bids=len(b),
        exact=(labels==b.trial_type).sum(),native_EEG=60,native_EOG=4,native_aux=7,
        bids_EEG=(c.type=='EEG').sum(),bids_EOG=(c.type=='EOG').sum(),scalp_as_EEG=(scalp&(c.type=='EEG')).sum(),
        aux_as_EEG=(aux&(c.type=='EEG')).sum(),bids_other=(c.type!='EEG').sum())
    return x,info

def main(base):
    a=verify_source(base);d=base/'s268';d.mkdir(exist_ok=True)
    all_data,stats=zip(*(native(base,pid,a)for pid in range(1,21)))
    t=pd.concat(all_data,ignore_index=True)
    assert not t.duplicated(['person','scheduled','inward']).any()
    q=pd.DataFrame(stats)
    t.to_csv(d/'legs.csv',index=False);q.to_csv(d/'files.csv',index=False)
    finish(t,q,d)
def matchings(a,b):
    a,b=np.asarray(a,dtype=int),np.asarray(b,dtype=int)
    if not np.all(np.isin(np.r_[a,b],[1,2,3,4]))or a.shape!=b.shape:raise ValueError
    return PAIRINGS[:,a-1]==b[None,:]
def timing(u):
    values=np.array(list(DUR.values()))
    d=np.abs(np.asarray(u)[:,None]-values)
    return np.array(list(DUR.keys()))[np.argmin(d,axis=1)]
def finish(t,q,d):
    out=ROOT/'results/S268';out.mkdir(exist_ok=True)
    q=q.drop(columns='person')
    q.agg(['sum','min','max']).rename_axis(index='stat').to_csv(out/'files.csv')
    z=t[t.inward==0].copy()
    r=t[t.inward==1].copy()
    joint=z.merge(r,on=['person','scheduled','slot','block','run'],suffixes=('_out','_in'),validate='one_to_one')
    assert len(joint)==len(r)
    u=t.groupby('person')
    g=t.assign(shift=t['sample']-t.cue,near=t.condition.map(DUR),missing=t.feedback==0,
        positive=t.feedback==1,negative=t.feedback==-1,det_match=t.detector==t.dir)
    g['correct']=(timing(g.interval)==g.condition);g['duration_correct']=(timing(g.duration)==g.condition)
    g['abs_deviation']=np.abs(g.interval-g.near);g['shifted']=g['shift']!=0
    a=g.groupby(['inward','condition']).agg(n=('dir','size'),people=('person','nunique'),
       cue_length=('near','min'),low=('interval','min'),median=('interval','median'),high=('interval','max'),
       abs_error=('abs_deviation','mean'),nominal_correct=('correct','sum'),duration_correct=('duration_correct','sum'),
       positive=('positive','sum'),negative=('negative','sum'),none=('missing','sum'),detector_matching=('det_match','sum'),
       shifted=('shifted','sum'),min_shift=('shift','min'),max_shift=('shift','max'))
    a.to_csv(out/'timing.csv')
    h=matchings(joint.dir_out,joint.dir_in)
    s=pd.DataFrame([dict(mapping=k,pairs=h.shape[1],opposite=int(score.sum()),
         same_speed=int((joint.fast_out==joint.fast_in).sum()),same_distance=int((joint.far_out==joint.far_in).sum()),
         joint_correct=int((score&(joint.condition_out==joint.condition_in)).sum()),
         people_all=int(pd.Series(score).groupby(joint.person).all().sum()))for k,score in zip(NAMES,h,strict=True)])
    s.to_csv(out/'opposites.csv',index=False)
    cross=joint.groupby(['dir_out','dir_in','bids_out','bids_in']).size().rename('n')
    cross.to_csv(out/'cross.csv')
    # Balance at the nominal design unit. Do not infer run boundaries from duration.
    f=[]
    for n in [16,48,480]:
        for key in ['code','dir','condition','fast','far']:
            w=z.pivot_table(index=['person',z.scheduled//n],columns=key,values='slot',aggfunc='size',fill_value=0)
            y=z.sort_values(['person','scheduled'])[key].to_numpy().reshape(-1,n)
            assert (w.sum(1)==n).all()
            _,i,c=np.unique(y,axis=0,return_inverse=True,return_counts=True)
            pid=z.person.to_numpy().reshape(-1,n)[:,0]
            npeople=pd.Series(pid).groupby(i).nunique().to_numpy()
            f.append(dict(size=n,field=key,paths=len(y),distinct=len(c),shared_by_others=(npeople[i]>1).sum(),
                         max_cross=npeople.max(),min_count=w.to_numpy().min(),max_count=w.to_numpy().max(),
                         balanced=(w.min(1)==w.max(1)).sum()))
    design=pd.DataFrame(f)
    design.to_csv(out/'balance.csv',index=False)
    check=z[['person','scheduled','timeout','feedback']].merge(r[['person','scheduled','code']],
         on=['person','scheduled'],how='left',validate='one_to_one')
    check['return_present']=check.code.notna()
    check.groupby(['timeout','feedback','return_present']).size().rename('trials').to_csv(out/'followup.csv')
    onset=t.groupby(['code','bids','bids_code']).size().rename('n')
    onset.to_csv(out/'annotation.csv')
    print(q.sum().to_dict())
    print(a.to_string());print(s.to_string(index=False))
    print(design.to_string(index=False))
    print(pd.crosstab(joint.dir_out,joint.dir_in))
    print(pd.crosstab(check.feedback,check.return_present))
if __name__=='__main__':main(Path(sys.argv[1]))
