"""S322. Preserve native timing and separate physical item, order and targets."""
from pathlib import Path
import io,os,sys,zipfile
import numpy as np
import pandas as pd
from attention_windows import header
from attention_design import native,ROOT
from replay_raw import part,dirname
from replay_inputs import verify,pin
K='on004018'
NAMES='Pz P3 P7 O1 Oz O2 P4 P8 P1 P5 PO7 PO3 POz PO4 PO8 P6 P2'.split()
def design(d,e):
    assert np.array_equal(np.unique(d.trialnumber),np.arange(1,41))
    a=d.onset.to_numpy(int)
    assert np.array_equal(a,d.onset) and (np.diff(a)>0).all()
    extra=len(e)-len(a)
    assert extra in (0,1) and np.array_equal(e[extra:]+1,a)
    t=a-1
    x=d.stimulusnumber.to_numpy(int)
    assert np.array_equal(x>200,d.istarget==1) and x.min()==1 and x.max()<=216
    trials=d.trialnumber.to_numpy(int)
    assert np.all(np.diff(trials)>=0)
    flags=x<=200
    items=x[flags].reshape(40,200)
    assert (np.sort(items)==np.arange(1,201)).all()
    assert (trials[flags].reshape(40,200)==np.arange(1,41)[:,None]).all()
    dt=np.diff(t)[np.diff(trials)==0]
    gap=int(np.median(dt))
    assert gap in (50,200)and np.abs(dt-gap).max()<=3
    j=np.flatnonzero(flags).reshape(40,200)
    order=np.take_along_axis(j,items.argsort(1),axis=1)
    assert (x[order]==np.arange(1,201)).all()
    assert d.groupby('trialnumber').condition.nunique().eq(1).all()
    task=(d.groupby('trialnumber').condition.first()=='boats').to_numpy()
    assert task.sum()==20
    return dict(marker=t,physical=x.astype('i2'),trial=trials.astype('i1'),index=order.astype('i4'),
         gap=gap,boats=task),dict(early_markers=extra,low=dt.min(),high=dt.max())
def windows(raw,t,scale,channels,trials):
    """Prefix sums in float64, exact bins never interpolated between streams."""
    pre=np.empty((len(t),len(scale)),'f4')
    post=np.empty_like(pre);traces=[];origin=[];offset=[0]
    for j in range(1,41):
        v=trials==j
        a=t[v][0]-200;z=(t[v][-1]+600-a+9)//10*10+a
        if a<0 or z>len(raw):raise ValueError('outside recording')
        if origin and a<prior:raise ValueError('overlapping padded streams')
        X=raw[a:z][:,channels].astype('f8')*scale
        assert np.isfinite(X).all()
        traces.append(X.reshape(-1,10,len(scale)).mean(1).astype('f4'))
        origin.append(a);offset.append(offset[-1]+len(traces[-1]))
        c=np.vstack([np.zeros(len(scale)),X.cumsum(0)])
        s=t[v]-a
        pre[v]=(c[s]-c[s-200])/200
        post[v]=(c[s+240]-c[s+80])/160
        prior=z
    for q in np.linspace(0,len(t)-1,17).astype(int):
        for A,l,r in [(pre,-200,0),(post,80,240)]:
            np.testing.assert_allclose(A[q],raw[t[q]+l:t[q]+r][:,channels].mean(0,dtype='f8')*scale,rtol=1e-6,atol=2e-6)
    return dict(continuous=np.concatenate(traces),offset=np.array(offset),origin=np.array(origin),
                post=post,pre=pre)
def extract(b,n):
    d=b/dirname(K,n)
    log=b/'s322features'/dirname(K,n);log.mkdir(parents=True,exist_ok=True)
    out=[]
    with zipfile.ZipFile(b/'s282meta'/(K+'.zip'))as z:
        for item in part(b,K,n):
            path=item['file'];pid=path.split('/')[0]
            f=d/K/path;h=verify(f,item);key=path.replace('_eeg.eeg','_events.tsv')
            table=z.read(key);df=pd.read_csv(io.BytesIO(table),sep='\t')
            vh,m,e=native(b,K,key)
            names,gain=header(vh)
            channels=[names.index(x)for x in NAMES]
            spec,check=design(df,e)
            hz=1000//spec['gap'];assert ('run-01'in path)==(hz==5)
            raw=np.memmap(f,dtype='<f4',mode='r').reshape(-1,len(names))
            y=windows(raw,spec['marker'],gain[channels],channels,spec['trial'])
            a=dict(**spec,**y,names=np.array(NAMES),raw_sha=h,header=pin(vh.read_bytes()),
                    table=pin(table),trigger=pin(vh.with_suffix('.vmrk').read_bytes()))
            g=log/f'{pid}-{hz}.npz';np.savez_compressed(g,**a)
            with np.load(g,allow_pickle=False)as w:
                for k,v in a.items():np.testing.assert_array_equal(w[k],v)
            out.append(dict(person=pid,hz=hz,source=h,feature=pin(g.read_bytes()),events=len(df),
                targets=len(df)-8000,items=8000,streams=40,samples=len(raw),bins=len(y['continuous']),
                **check))
    s=pd.DataFrame(out)
    assert len(s)==4 and s.groupby('person').hz.nunique().eq(2).all()
    s.to_csv(log/'shape.csv',index=False)
    print('native match',n,len(s),s.events.sum(),s.samples.sum(),s.bins.sum(),flush=True)
def summary(b):
    d=b/'s322features'
    f=pd.concat([pd.read_csv(d/dirname(K,j)/'shape.csv')for j in range(1,9)])
    assert len(f)==f.source.nunique()==f.feature.nunique()==32
    assert f.groupby('person').hz.nunique().eq(2).all()
    seq=set()
    for j in range(1,9):
        for p in sorted((d/dirname(K,j)).glob('*.npz')):
            assert pin(p.read_bytes())in set(f.feature)
            with np.load(p,allow_pickle=False)as r:
                x=r['physical'];x=x[x<=200].reshape(40,200)
                assert np.array_equal(r['names'],NAMES)
                seq.update(v.tobytes()for v in x)
    assert len(seq)==1280
    g=f.groupby('hz').agg(people=('person','nunique'),events=('events','sum'),streams=('streams','sum'),
      samples=('samples','sum'),image_displays=('items','sum'),others=('targets','sum'),
      extra_early_triggers=('early_markers','sum'),min_interval=('low','min'),max_interval=('high','max'),
      total_bins=('bins','sum'))
    dst=ROOT/'results/S322';dst.mkdir(exist_ok=True);g.to_csv(dst/'native.csv');print(g)
if __name__=='__main__':
    b=Path(sys.argv[1])
    if sys.argv[2]=='summary':summary(b)
    else:extract(b,int(sys.argv[2]))
