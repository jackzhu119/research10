"""S754. Device actions are different from instructions and displayed feedback.
Flags and cues go to a separate sidecar. Flash membership comes only from the
physical x_y channels. No inferred decisions for unrecorded character choices.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys,os
import numpy as np,pandas as pd
from erp_extract import parse_edf,eeg_view
from first_order import BASE,ROOT,tab
from physionet_panels import (NEW,EXIST,COUNT,PARTS,manual,manifest,path,request,jobs,sha)
from rotation_decomposition import save
from typing_packets import digest

OUT=BASE/'s754inputs'
TRUTH=BASE/'s754answers'
TIMES=BASE/'s754timing'
EYE=BASE/'s754eye'
VIEW=BASE/'s380views'
TAGS=['ET'+side+f for side in ['Left','Right']for f in ['EyeValid','EyeGazeX','EyeGazeY','PupilSize']]


def name(a,source=OUT):
    return source/a['panel']/('%04d.npz'%a['index'])


def rows(g):
    d=manifest(g)
    for j,a in enumerate(d):
        a.update(index=j,group='%s%02d'%(g,j//PARTS+1))
    if g in EXIST:
        by_hash={}
        for q in sorted(VIEW.glob(g+'-*/receipt.csv')):
            if q.parent.name.endswith("-00"):continue  # repeated schema pilots
            for row in pd.read_csv(q).itertuples():
                assert row.sha256 not in by_hash
                by_hash[row.sha256]=(q.parent.name,row.index,row.source)
        assert len(d)==len(by_hash)
        for a in d:
            h,j,p=by_hash[a['sha256']]
            assert a['path']==p
            a.update(source=h,prior=j)
    return d


def read_again(blob,keys):
    """Reparse supplementary signals in a separate record view."""
    n=int(blob[252:256])
    names=[blob[k:k+16].decode().strip()for k in range(256,256+16*n,16)]
    def column(skip):
        return np.frombuffer(blob,dtype='S8',count=n,offset=256+n*skip).astype(float)
    a,b,c,d,size=[column(h)for h in (104,112,120,128,216)]
    lo=np.r_[0,size.astype(int).cumsum()]
    source=np.frombuffer(blob,dtype='<i2',offset=int(blob[184:192])).reshape(int(blob[236:244]),-1)
    out={}
    for k in keys:
        if k not in names:continue
        idx=names.index(k)
        assert names.count(k)==1
        x=source[:,lo[idx]:lo[idx+1]].ravel().astype(float)
        assert x.min()>=c[idx] and x.max()<=d[idx] and b[idx]>a[idx] and d[idx]>c[idx]
        rate=(b[idx]-a[idx])/(d[idx]-c[idx])
        z=a[idx]+rate*(x-c[idx])
        if k.startswith(('ET','EEG_')):out[k]=z
        else:
            np.testing.assert_allclose(z,np.rint(z),rtol=0,atol=.04)
            out[k]=np.rint(z).astype(int)
    return out


def check_ancestor(a,obs,x,y):
    for k,z in [('s',obs),('x',x),('y',y)]:
        p=VIEW/a['source']/('%03d-%s.npz'%(a['prior'],k))
        with np.load(p)as t:
            assert set(t)==set(z)
            for j,v in z.items():np.testing.assert_array_equal(t[j],v)


def eye(a,q,tick,table):
    have=[s for s in TAGS if s in q]
    if not have:
        return dict(eyes=0,within=0,valid=0,invalid=0,badvalid=0,badinvalid=0)
    assert have==TAGS
    z=np.stack([q[k]for k in TAGS]).reshape(2,4,-1)
    u=z[:,0]
    assert np.allclose(u,np.rint(u)) and np.isin(np.rint(u),[0,1]).all()
    valid=u>.5
    pupil=z[:,3]>0.
    win=[]
    for k in table.itertuples():
        begin=tick[k.trial]
        assert begin>=384
        win.append(np.all(q['PhaseInSequence'][begin-384:begin-192]==1))
    save(name(a,EYE),eye=z,names=TAGS,phase=q['PhaseInSequence'].astype(np.int8))
    return dict(eyes=1,within=sum(win),valid=valid.sum(),invalid=(~valid).sum(),
                badvalid=(valid&~pupil).sum(),badinvalid=(~valid&pupil).sum())


def prepare(a):
    g=a['panel']
    if g in NEW and not path(a).is_file():raise FileNotFoundError(a['group'])
    if g in EXIST:
        original=BASE/'s380raw'/a['source']/a['path']
        if original.exists():
            b=original.read_bytes()
            assert sha(b)==a['sha256']
        else:
            b=request(a,retain=False)
    else:
        b=request(a,retain=True)
    state=[]
    signal,obs,y=parse_edf(b,state)
    # Some EDF files open with an 8-sample Phase 2 stub without a
    # display, target or output. Count and retain its index separately.
    nonempty=y['events']>0
    initial=np.flatnonzero(~nonempty)
    for j in initial:
        st=state[j]
        assert y['status'][j]=='empty' and y['cue'][j]<0 and y['selected'][j]<0
        assert st['exposures']==0 and st['selected_at']<0 and st['end']-st['start']<=8
    assert nonempty.any() and (obs['trial']>=0).all()
    if len(initial):
        obs['trial']=(nonempty.cumsum()-1)[obs['trial']]
        for k in ('status','events','cue','selected'):y[k]=y[k][nonempty]
    table=pd.DataFrame(state).loc[nonempty].reset_index(drop=True)
    table['recorded_phase']=table.trial
    table['trial']=np.arange(len(table))
    table['code']=y['selected']
    x=eeg_view(signal,obs)
    if g in EXIST:check_ancestor(a,obs,x,y)
    n=len(table)
    m=obs['mask']
    t=obs['tick'];j=obs['trial']
    q=read_again(b,['StimulusBegin','PhaseInSequence','SelectedTarget','SelectedRow','SelectedColumn',
                   'DisplayResult','DisplayResults','FakeFeedback','EEG_Pz']+(TAGS if g=='H'else []))
    np.testing.assert_array_equal(t,np.flatnonzero(np.diff(q['StimulusBegin'],prepend=0)==1))
    np.testing.assert_allclose(signal[:,obs['channels'].index('Pz')],q['EEG_Pz'],rtol=0,atol=1e-9)
    assert (q['PhaseInSequence'][t]==2).all()
    assert (j>=0).all()and (np.diff(j)>=0).all()and set(j)==set(range(n))
    assert x['supported'].all()
    assert (table.exposures==np.bincount(j)).all()
    start=t[np.r_[True,np.diff(j)>0]]
    last=t[np.r_[np.diff(j)>0,True]]
    table['first']=start
    np.testing.assert_array_equal(last,table['last'])
    np.testing.assert_array_equal(m[np.arange(len(m)),y['cue'][j]],y['flags'])
    assert (y['status']=='usable').all()
    assert (np.diff(t)>0).all()
    table['delay']=table.selected_at-last
    table['stop']=np.minimum(table.end,np.where(table.display_at<0,table.end,table.display_at))
    table['until_first']=np.r_[start[0],start[1:]-last[:-1]]
    size=m.shape[1]
    table['valid']=(table.output_unique.between(1,size)&table.post_values.eq(1)&
                     table.output_unique.eq(table.code+1)&table.selected_active.eq(0)&
                     table.selection_phase.eq(3)&table.delay.gt(0)&table.override.eq(0))
    table['coordinate_known']=False
    table['coordinate_mismatch']=False
    for k in table.itertuples():
        if not k.valid:continue
        idx=k.selected_at
        assert q['SelectedTarget'][idx]-1==k.code
        if 'SelectedRow'in q and 'SelectedColumn'in q:
            r=q['SelectedRow'][idx];c=q['SelectedColumn'][idx]
            if r>0 and c>0:
                table.loc[k.trial,'coordinate_known']=True
                table.loc[k.trial,'coordinate_mismatch']=((r-1)*obs['shape'][1]+c-1)!=k.code
    table['onsets_inside']=np.bincount(j[(t-51>=table.start.values[j])&(t+154<=table.stop.values[j])],minlength=n)
    table['onsets_preoutput']=np.bincount(j[t+154<=table.selected_at.values[j]],minlength=n)
    table['soa_min']=np.minimum.reduceat(np.where(np.r_[np.diff(j),1]==0,np.r_[np.diff(t),99999],99999),
                                         np.r_[0,np.flatnonzero(np.diff(j)>0)+1])
    table['soa_max']=np.maximum.reduceat(np.where(np.r_[np.diff(j),1]==0,np.r_[np.diff(t),0],0),
                                         np.r_[0,np.flatnonzero(np.diff(j)>0)+1])
    more=eye(a,q,start,table)if g=='H'else {}
    if g in NEW:
        save(name(a),**obs,**x)
        save(name(a,TRUTH),**y)
    f=name(a,TIMES).with_suffix('.csv')
    f.parent.mkdir(exist_ok=True,parents=True)
    table.to_csv(f,index=False)
    if g in EXIST:
        from grid_states import measure
        measure(a,b,table)
    return dict(**a,bytes=len(b),stubs=len(initial),trials=n,flashes=len(t),supported=x['supported'].sum(),
            n_options=size,min_length=table.exposures.min(),max_length=table.exposures.max(),
            valid_action=table.valid.sum(),any_output=table.output_unique.gt(0).sum(),
            conflicts=(table.post_values>1).sum(),no_override=table.override.eq(0).sum(),
            override=table.override.gt(0).sum(),unknown_override=table.override.lt(0).sum(),
            min_delay=table.delay.min(),max_delay=table.delay.max(),
            display=table.display_at.gt(0).sum(),late=table.display_at.gt(last).sum(),
            coordinate_known=table.coordinate_known.sum(),coordinate_mismatch=table.coordinate_mismatch.sum(),
            soa_min=table.soa_min.min(),soa_max=table.soa_max.max(),inside=table.onsets_inside.sum(),
            preoutput=table.onsets_preoutput.sum(),min_inside=table.onsets_inside.min(),
            gap_min=table.until_first.min(),**more)


def receipt(g):
    out=[]
    for source in [TIMES,OUT,TRUTH,EYE]:
        if source in (OUT,TRUTH)and g not in NEW:continue
        if source==EYE and g!='H':continue
        paths=list((source/g).glob('*'))
        if source!=EYE:assert len(paths)==COUNT[g]
        out.append(dict(panel=g,view=source.name,**digest(paths)))
    return out


def verify(g):
    assert pd.read_csv(ROOT/('results/S754/hash_'+g+'.csv')).to_dict('records')==receipt(g)


def build(g,workers=3):
    tasks=rows(g)
    with ProcessPoolExecutor(workers)as pool:
        data=pd.DataFrame(list(pool.map(prepare,tasks)))
    report(g,data)


def report(g,data):
    assert not data.path.duplicated().any()
    original=rows(g)
    data=data.sort_values('index').reset_index(drop=True)
    assert list(data.sha256)==[t['sha256']for t in original]
    assert list(data.path)==[t['path']for t in original]
    data.to_csv(TIMES/(g+'.csv'),index=False)
    groups=[]
    for (phase,c),d in data.groupby(['phase','condition']):
        r=dict(panel=g,condition=c,phase=phase,people=d.person.nunique(),files=len(d),
            duplicate=d.sha256.duplicated().sum(),choices=d.n_options.min())
        assert d.n_options.nunique()==1
        for j in d.loc[:,'bytes':]:
            if j=='n_options':continue
            if j.startswith('min_')or j.endswith('_min'):r[j]=d[j].min()
            elif j.startswith('max_')or j.endswith('_max'):r[j]=d[j].max()
            else:r[j]=d[j].sum()
        groups.append(r)
    tab(754,'audit_'+g,groups)
    tab(754,'hash_'+g,receipt(g))
    verify(g)
    print(pd.DataFrame(groups).to_string(index=False),flush=True)


BATCH=BASE/'s754batches'


def batch(g,j):
    assert g in EXIST
    sub=f'{g}-{j:02d}'
    jobs=[u for u in rows(g)if u['source']==sub]
    assert jobs and all((BASE/'s380raw'/sub/u['path']).exists()for u in jobs)
    with ProcessPoolExecutor(2)as pool:
        df=pd.DataFrame(list(pool.map(prepare,jobs)))
    BATCH.mkdir(exist_ok=True)
    df.to_csv(BATCH/(sub+'.csv'),index=False)
    print(sub,len(df),df.trials.sum(),flush=True)


if __name__=='__main__':
    g,k=sys.argv[1:3]
    if k=='batch':batch(g,int(sys.argv[3]))
    elif k=='combine':report(g,pd.concat([pd.read_csv(p)for p in BATCH.glob(g+'-*.csv')]))
    else:build(g,int(k))
