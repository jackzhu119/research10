"""S592. Verify the small replay API without reading held outcomes."""
import sys,json
from hashlib import sha256
from time import perf_counter_ns
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from mi_replay import (SEVEN,WIDE,Head,Replay,Stream,covariance,rest,pack,norm,branch)
from rest_blind import heads
from rest_compare import BASE,ROOT,OUT,VIEWS,CHECK,digest,tab
from rest_mdm import measured,subset,score
from transport_blind import ROOT2,verified
from multisite_source import GRAZ
from rotation_decomposition import save

AUDIT=BASE/'s592check'
WEIGHTS=BASE/'s592model'
TAGS=['base','1','2','cho','dreyer','graz']


def build():
    a=heads()
    W=[]
    for label,size,chs in [('intact',7,SEVEN),('full',14,WIDE)]:
        target=WEIGHTS/f'model{size}.npz'
        save(target,tri=pack(a[label+'_inverse']),scale=a[label+'_scale'],
             d=size-1,channels=chs)
        h=Head.load(target)
        np.testing.assert_allclose(h.inv,a[label+'_inverse'],atol=1e-13)
        W.append(dict(channels=size,sha=digest(target),file_bytes=target.stat().st_size,
                 fold_count=5,scalars=pack(h.inv).size+h.scale.size))
    tab(592,'weights',W)


def sessions():
    return [(g,k)for t in TAGS for g,keys in verified(t) for k in keys]


def one(item):
    name,k=item
    q=VIEWS/'inputs'/(k+'.npz')
    manifest=json.loads((CHECK/(k+'.json')).read_text())
    assert digest(q)==manifest['inputs']
    with np.load(q)as f:ref=f['rest'];x=f['task']
    with np.load(OUT/(k+'.npz'))as f:old=dict(f)
    with np.load(ROOT2/(k+'.npz'))as f:masks=dict(f)
    assert old['prefix'][:20].all() and old['prefix'].sum()==20
    diagnostics=dict(dataset=name,key=k,n=len(x),later=len(x)-20,
                     raw_error=0.,mask_error=0.,actual_error=0.,changes=0,comparisons=0,
                     removed=0,raw_comparisons=0,six_inputs=0)
    forecasts={}
    def pair(a,b,field):
        assert a.shape==b.shape and np.isfinite(a-b).all()
        error=float(abs(a-b).max())
        if error>1.e-7:raise ValueError((name,k,error,field))
        diagnostics[field]=max(diagnostics[field],error)
        diagnostics['changes']+=int(((a>0)!=(b>0)).sum())
        diagnostics['comparisons']+=a.size
        if field=='actual_error':diagnostics['raw_comparisons']+=a.size
    for h,n in [('full',14),('intact',7)]:
        g=Head.load(WEIGHTS/f'model{n}.npz')
        if n==7:
            p=subset(WIDE,SEVEN)
            ref=measured(ref,p);x=measured(x,p)
        model=Replay.prepare(g,ref,x[:20] if n==7 else None)
        state=AUDIT/'compiled'/(k+'-'+str(n)+'.npz')
        state.parent.mkdir(exist_ok=True,parents=True)
        if not state.exists():model.save(state)
        unit=Replay.load(state)
        a=unit.activate().scores(x)
        pair(a,old[h]-old[h+'_rest'][:,None],'raw_error')
        forecasts[h]=a.mean(0)
        forecasts[h+'_zero']=old[h].mean(0)
        forecasts[h+'_warning']=unit.bias.mean()
    P=[];controls=[]
    for ch in SEVEN:
        active=unit.activate(ch)
        p=subset(SEVEN,active.names)
        y=active.scores(measured(x[20:],p))
        pair(y,masks[ch+'_personal'],'mask_error')
        diagnostics['removed']+=y.size
        P.append(y.mean(0))
        controls.append([masks[ch+'_spline'].mean(0),old[ch+'_refit'].mean(0)])
    forecasts.update(paired=np.array(P),controls=np.array(controls))
    if name.startswith('Graz'):
        physical(k,unit,pair,old,masks,manifest,diagnostics)
    z=AUDIT/'scores'/(k+'.npz')
    save(z,**forecasts)
    diagnostics.update(seal=digest(z))
    if diagnostics['changes']!=0:raise ValueError('decision changed')
    return diagnostics


def pieces(stream,x):
    # Uneven raw input blocks crossing filter and command boundaries.
    return np.concatenate([stream.push(x[:,j:j+2047])for j in range(0,x.shape[1],2047)],axis=1)


def physical(k,stored,pair,old,masks,meta,diagnostics):
    _,person,v=k.split('-')
    f=BASE/'external'/('A'+person+('T'if v=='1'else 'E')+'.mat')
    assert digest(f)==meta['legacy_sha']
    data=loadmat(f,simplify_cells=True)['data']
    # No hand labels here. Equality of event timestamps is checked separately.
    # Use the sealed hand-opportunity times from preparation only.
    file=AUDIT/'ticks'/(k+'.npz')
    with np.load(file)as indices:ticks=indices['ids']
    assert ticks.shape==(6,24)
    fs=250
    names=SEVEN[::-1]
    def select(t,nms,low=None,high=None):
        return t['X'][slice(low,high),[GRAZ.index(c)for c in nms]].T
    q=rest(select(data[0],names),names,fs)
    cut=int(ticks[0,19])+fs
    stream=Stream(SEVEN,fs)
    prefix=pieces(stream,select(data[-6],SEVEN,high=cut))
    z=prefix[:,ticks[0,:20,None]+np.arange(fs)].transpose(1,0,2)
    c=covariance(z)
    h=Replay.prepare(stored.head,q,c)
    np.testing.assert_allclose(stored.offset,h.offset,atol=1.e-8)
    pair(h.activate().scores(c),old['intact'][:,:20]-old['intact_rest'][:,None],'actual_error')
    for ch in SEVEN:
        active=h.activate(ch)
        given=active.names
        assert ch not in given and len(given)==6
        rows=[]
        for j,t in enumerate(data[-6:]):
            if j==0:
                # Only surviving filter states. No unobserved reference value.
                sub=stream.restrict(given)
                x=select(t,given,low=cut)
                pos=ticks[0,20:]-cut
            else:
                sub=Stream(given,fs)
                x=select(t,given)
                pos=ticks[j]
            assert x.shape[0]==6 and np.min(pos)>=0
            clean=pieces(sub,x)
            rows.append(covariance(clean[:,pos[:,None]+np.arange(fs)].transpose(1,0,2)))
            diagnostics['six_inputs']+=x.size
        a=active.scores(np.concatenate(rows))
        pair(a,masks[ch+'_personal'],'actual_error')


def verify():
    build()
    jobs=sessions()
    assert len(jobs)==len(set(k for _,k in jobs))==369
    with ProcessPoolExecutor(3)as pool:x=pd.DataFrame(pool.map(one,jobs,chunksize=3))
    x.to_csv(AUDIT/'replay.csv',index=False)
    rows=[]
    for name,b in x.groupby('dataset'):
        row=dict(dataset=name,sessions=len(b),seal=sha256(''.join(b.seal).encode()).hexdigest())
        row.update({c:b[c].sum()for c in ('n','later','comparisons','changes','removed','raw_comparisons','six_inputs')})
        row.update({c:b[c].max()for c in ('raw_error','mask_error','actual_error')})
        rows.append(row)
    ans=pd.DataFrame(rows)
    tab(592,'replay',ans)
    print(ans.drop(columns='seal').to_string(index=False))


def time_cost():
    """Float64 payloads, not Python object size, firmware size or total RAM."""
    from time import perf_counter_ns
    from threadpoolctl import threadpool_limits
    from statistics import median
    from rest_mdm import score as original
    h=heads()
    p=Head.load(WEIGHTS/'model7.npz')
    k='graz-01-1'
    with np.load(VIEWS/'inputs'/(k+'.npz'))as f:
        s=subset(WIDE,SEVEN)
        c=measured(f['task'],s)
        quiet=measured(f['rest'],s)
    u=Replay.prepare(p,quiet,c[:20])
    branch0=u.activate('C3')
    mask=subset(SEVEN,branch0.names)
    x=measured(c[20:],mask)
    inv=h['C3_inverse'];scale=h['C3_scale']
    with np.load(OUT/(k+'.npz'))as w:
        bias=original(x[:1],inv,scale)-w['C3_refit'][:,:1]
        np.testing.assert_allclose(original(x,inv,scale)-bias,w['C3_refit'])
    small=pack(p.inv).size+p.scale.size
    bank=sum(pack(h[ch+'_inverse']).size+h[ch+'_scale'].size for ch in SEVEN)
    branch_state=pack(u.q).size+u.offset.size+u.bias.size
    direct_bias=8*5
    views=[dict(system='single',template_f64=small,calibration_f64=branch_state,
        numeric_bytes=8*(small+branch_state),intact_only_bytes=8*small,
        mask_only_bytes=0,history_bytes=c[:20].nbytes,
        expanded_parameter_bytes=p.inv.nbytes+p.scale.nbytes+u.q.nbytes+u.offset.nbytes+
            u.bias.nbytes+sum(t.nbytes for t in branch0.parts)+branch0.bias.nbytes),
           dict(system='bank',template_f64=small+bank,calibration_f64=direct_bias,
        numeric_bytes=8*(small+bank+direct_bias),intact_only_bytes=8*small,
        mask_only_bytes=8*bank,history_bytes=0,
        expanded_parameter_bytes=p.inv.nbytes+p.scale.nbytes+
            sum(h[ch+'_inverse'].nbytes+h[ch+'_scale'].nbytes for ch in SEVEN)+direct_bias*8)]
    tab(592,'parameters',views)
    # Unvalidated score kernels compare like-for-like, including lift and centering.
    # Also time the deployment API, construction, and signal preprocessing separately.
    from mi_replay import lift,epochs
    def single(z):
        return p.raw(lift(z,*branch0.parts))-branch0.bias[:,None]
    def bank0(z):
        return original(z,inv,scale)-bias
    np.testing.assert_allclose(single(x),branch0.scores(x))
    ex=np.random.default_rng(592).normal(size=(1,6,750))
    stages={'single_kernel':(lambda:single(x[:1]),200),
        'refit_kernel':(lambda:bank0(x[:1]),200),
        'single_with_validation':(lambda:branch0.predict(x[:1]),100),
        'activate':(lambda:u.activate('C3'),100),
        'compile_history':(lambda:Replay.prepare(p,quiet,c[:20]),8),
        'filter_3sec_250':(lambda:epochs(ex,branch0.names,250,branch0.names),15)}
    t=[]
    with threadpool_limits(limits=1):
        for f,n in stages.values():f()
        for rep in range(17):
            for stage in list(stages)[::1-2*(rep%2)]:
                f,n=stages[stage]
                start=perf_counter_ns()
                for i in range(n):f()
                t.append(dict(stage=stage,rep=rep,n=n,us=(perf_counter_ns()-start)/1000/n))
    v=pd.DataFrame(t)
    v.to_csv(AUDIT/'timer.csv',index=False)
    w=v.groupby('stage',as_index=False).agg(median_us=('us','median'),
        q25=('us',lambda x:x.quantile(.25)),q75=('us',lambda x:x.quantile(.75)),repeats=('us','size'))
    tab(592,'timer',w)
    print(views);print(w.to_string(index=False))


if __name__=='__main__':
    verify()
    time_cost()
