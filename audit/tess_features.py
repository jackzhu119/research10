"""S608. Feature-only extraction by true physical clocks. No outcome used."""
import sys,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.linalg import helmert
from tess_gdf import (gdf,get_channels,physical,signals,FS,Parts,CHECK,VIEWS,BASE,ROOT,zipfile,
                      CHANNELS,SEVEN,save,digest,tab,identity)
from rest_sources import digest as hashfile


def data(d):
    f=CHECK/f'audit{d}.csv'
    # Legacy staging columns are raw terminal categories, not outcomes.
    a=pd.read_csv(f).rename(columns={q+'_'+s:q+'_'+v for q in ('lh','rh')
                        for s,v in [('timeout','end2'),('miss','end4')]})
    if d==3 and 'lh_timeout' in pd.read_csv(f,nrows=0).columns:a.to_csv(f,index=False)
    return a


def tag(c):
    return VIEWS/f'd{c[1]}'/(c+'.npz')


def norm_windows(v):
    assert v.ndim==3 and v.shape[2]==FS
    x=helmert(v.shape[1])@(v-v.mean(-1,keepdims=True))
    c=x@x.swapaxes(-1,-2);tr=c.trace(axis1=1,axis2=2)
    if not (np.isfinite(c).all()and np.all(tr>0)):raise ValueError('Invalid signal power')
    return c/tr[:,None,None]


def resting(seg):
    assert seg.shape[1]==FS*21
    a,fr=signals(seg,FS)
    assert fr==FS
    return norm_windows(a[:,FS:].reshape(len(a),20,FS).transpose(1,0,2))


def binding(w):
    """Never join with a future event for scoring. Also count clock errors."""
    w=w.copy()
    w['before']=''
    w['next_quiet']=''
    w['gap_seconds']=np.nan
    w['nominal']=''
    w['joint_id_matches']=0
    w['future_match']=0
    w['end_time']=w.gdf_time+w.seconds
    w['duplicate']=w.payload.duplicated(keep=False).astype(int)
    w['s1_pilot']=((w.d==3)&(w.person==501)).astype(int)
    w['eligible']=False
    for _,u in w[w.kind!='offline'].groupby(['person','day']):
        c=u[u.kind=='quiet'].sort_values('gdf_time')
        o=u[u.kind=='online']
        for j,r in o.iterrows():
            old=c[c.end_time<=r.gdf_time]
            new=c[c.gdf_time>=r.end_time]
            if len(old):
                w.loc[j,'before']=old.iloc[-1].code
                w.loc[j,'gap_seconds']=r.gdf_time-old.iloc[-1].end_time
            if len(new):w.loc[j,'next_quiet']=new.iloc[0].code
            click=c[c.session==r.session]
            w.loc[j,'joint_id_matches']=len(click)
            if len(click)==1:
                w.loc[j,'nominal']=click.iloc[0].code
                w.loc[j,'future_match']=int(click.iloc[0].gdf_time>r.gdf_time)
        if len(c)>1:print('Notice, multiple quiet sessions in a day',len(c))
    return w


def record(d,j):
    with zipfile.ZipFile(Parts(d))as z:
        e=z.infolist()[j]
        b=z.read(e)
    return gdf(b)


def process(r):
    z,x,names,t,c=record(r.d,r.j)
    assert z['sha256']==r.sha256 and z['payload']==r.payload
    keep=get_channels(names)
    if not keep:raise ValueError('unsupported sensors')
    v=physical(x,names,keep)
    if not np.isfinite(v).all():raise ValueError('nonfinite')
    if r.kind=='quiet':
        if c.tolist()!=[55555,10,50,51,52,11,55555]:raise ValueError('Missing quiet codes')
        s1,s2=t[1],t[5]
        assert (0<=s1 and s1+21*FS<=t[2] and t[4]<s2 and s2+21*FS<=t[6]<=v.shape[1])
        items=dict(start=resting(v[:,s1:s1+21*FS]),post=resting(v[:,s2:s2+21*FS]))
        events=0
    else:
        assert r.kind=='online'
        if r.d==1:
            i=int(r.start_ordinal)
            t,c=t[i:],c[i:]
        cue=t[(c==769)|(c==770)]
        start=t[(c==7691)|(c==7701)]
        assert len(start)==len(cue)>0 and (cue<start).all()
        assert (cue+FS<=start).all() or (r.d==1 and r.cut_cue==1)
        assert start[-1]+FS<=v.shape[1] and (start[1:]>start[:-1]+FS).all()
        events=len(start)
        clean,fs=signals(v,FS)
        assert fs==FS
        def make(tt):
            sub=tt[:,None]+np.arange(FS)
            return norm_windows(clean[:,sub].transpose(1,0,2))
        items=dict(cue=make(cue),execution=make(start))
    out=tag(r.code)
    save(out,**items,channels=keep)
    return r.code,hashfile(out),events


def extract(d):
    w=binding(data(d))
    # Only verified records. Exceptions go to the audit for resolution.
    w['raw_ready']=((w.kind=='quiet')&(w.get('complete',0)==1)|
                  ((w.kind=='online')&(w.aligned==1)))&(w.sites>=7)&(w.ordered==1)
    rows=w[w.raw_ready]
    print('processing',len(rows),'of',len(w),'nonoffline omissions',
           len(w[(~w.raw_ready)&(w.kind!='offline')]),flush=True)
    with ProcessPoolExecutor(2)as ex:
        v=list(ex.map(process,
            [box(m)for m in rows.to_dict(orient='records')]))
    w['feature_hash']=w.code.map({k:h for k,h,_ in v}).fillna('')
    w['n_kept']=w.code.map({k:n for k,_,n in v}).fillna(0).astype(int)
    w['eligible']=w.raw_ready&(w.duplicate==0)
    w['ready_rest']=w.eligible&(w.before.isin(w.loc[w.eligible&(w.kind=='quiet'),'code']))
    w['chronology_ok']=w.eligible&(w.kind=='online')&((w.clock_delta.abs()<=1.1)|w.get('clock_supported',False))
    w.to_csv(CHECK/f'features{d}.csv',index=False)
    print(w.groupby(['kind','eligible','ready_rest']).size().to_string())
    print('nominal wrong',w.future_match.sum(),'of',(w.nominal!='').sum())


from types import SimpleNamespace
def box(x):return SimpleNamespace(**x)


def prepared(d):
    w=pd.read_csv(CHECK/f'features{d}.csv',dtype={'code':str})
    for k in ['nominal','before','next_quiet','feature_hash']:
        w[k]=w[k].fillna('')
    return w


def verified(r):
    path=tag(r.code)
    if hashfile(path)!=r.feature_hash:raise ValueError('Source fingerprint')
    with np.load(path,allow_pickle=False)as v:return {key:v[key]for key in v.files}


if __name__=='__main__':
    for d in sys.argv[1:]:extract(int(d))
