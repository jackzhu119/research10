"""S325. Apply the design-only estimator on prespecified layouts and references."""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from measure_source import BASE,ROOT
from event_inverse import system,quadratic,batch
from inverse_risk import bank
from voice_shift import pairs,rng,setup,ordinary
from spectral_bridge import center
from stats_common import describe,holm

@lru_cache(None)
def rules():
    labels,w=bank(9,3)
    return {key:quadratic(labels,v)for key,v in w.items()}
def score(W):
    # Algebraically the invariant maps may work on raw measurements.
    # Remove batch means inside a batch to avoid fourth-order cancellation.
    P=setup()[0]
    Ab=P@np.linalg.pinv(P)
    v=W-Ab@W
    estimates={k:batch(v if k in ('balanced','invariant')else W,q)for k,q in rules().items()}
    G=W@W.transpose(0,2,1)
    estimates['ordinary']=ordinary(G)
    L=setup()[1];M=L@G@L.T
    estimates['plugin']=(M.trace(axis1=1,axis2=2)**2-np.sum(M*M,(1,2)))*.5
    return estimates
def risk(Y,H):
    m=len(Y)
    t=H.reshape(m,18,-1)
    ref=ordinary(t@t.transpose(0,2,1))
    e=(center(Y)**2).sum((1,2,3))/18
    assert e.min()>0
    q=score(Y.reshape(m,18,-1))
    return ref,e,q
def losses(ref,e,q):
    out={}
    for k,v in q.items():
        a=(v-ref)/e**2
        out[k]=a*a
    return out
def voice(d):
    logs=[]
    for i in [152,128,195,54]:
        Q=list(pairs(i))
        for j in range(0,len(Q),64):
            h=Q[j:j+64];keys=[a for a,v in h]
            y=np.stack([q[1]for q in h]);m=len(y);p=y.shape[-1]
            ref,e,nat=risk(y[:,:2],y[:,2:])
            Z=np.stack([rng(i,*key,'batch').standard_normal((6,p))for key in keys])
            off=setup()[0]@Z*np.sqrt(e[:,None,None]/p)
            for a in [0.,1.,4.]:
                r=nat if not a else score(y[:,:2].reshape(m,18,p)+a*off)
                v=losses(ref,e,r)
                v['known']=((nat['ordinary']-ref)/e**2)**2
                v['change']=abs(r['invariant']-nat['invariant'])/e**2
                assert max(v['change'])<1.e-9
                logs.append(pd.DataFrame(v).assign(source=i,unit=[k[0]for k in keys],
                  rep=[k[1]for k in keys],layout=[k[2]for k in keys],level=a))
    z=pd.concat(logs,ignore_index=True)
    z.to_csv(d/'losses.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    h=z.groupby(['source','level','unit']).mean(numeric_only=True).reset_index()
    a=collect(h,['source','level'])
    a=a.merge(z.groupby(['source','level']).agg(max_change=('change','max'),panels=('change','size')).reset_index())
    earlier=pd.read_csv(ROOT/'results/S318/risk.csv')
    for col,old in [('joint','leave'),('balanced','balanced'),('plugin','plugin'),('ordinary','ordinary'),('known','known')]:
        v=earlier[earlier.method==col].sort_values(['source','level']).risk.to_numpy()
        np.testing.assert_allclose(a[old],v,atol=1.e-12,rtol=2.e-8)
    a.to_csv(ROOT/'results/S325/speech.csv',index=False)
    print(a[['source','level','units','balanced','invariant','relative','positive','leave','unrestricted']].round(6).to_string(index=False))
def layout():
    p=np.random.default_rng(325940).permutation(200)
    a=np.array([np.roll(p,j)[:9] for j in range(200)])
    assert np.all(np.bincount(a.ravel())==9)
    return a
def eeg(source,j):
    if source=='things':
        path=BASE/f's308-things-{j:02}/features.npz'
        with np.load(path,allow_pickle=False)as a:return {v:a[v].astype(float)for v in ['post','pre']}
    hz=int(source.removesuffix('Hz'))
    path=BASE/f's322features/wave-on004018-{j//2+1:02}/sub-{j+1:02}-{hz}.npz'
    with np.load(path,allow_pickle=False)as a:
        ii=a['index'];assert ii.shape==(40,200)
        return {v:a[v][ii].astype(float)for v in ['post','pre']}
def block(x,index):
    R,n,p=x.shape
    assert R in (40,80) and n==200 and p==17
    u=R//4
    ref=np.stack([x[2*u:3*u].mean(0),x[3*u:].mean(0)])
    ref=ref[:,index].transpose(1,0,2,3)
    parts=[]
    for j in range(u):
        Y=x[[j,j+u]][:,index].transpose(1,0,2,3)
        t,e,q=risk(Y,ref)
        parts.append(pd.DataFrame(losses(t,e,q)).assign(pair=j,layout=np.arange(len(index))))
    y=pd.concat(parts,ignore_index=True)
    assert len(y)==u*200 and np.isfinite(y.values).all()
    return y
def collect(u,keys):
    rows=[]
    for key,d in u.groupby(keys):
        v={n:d[n].mean()for n in ['balanced','invariant','leave','unrestricted','ordinary','plugin']}
        if 'known'in d:v['known']=d.known.mean()
        gain=d.balanced-d.invariant
        x=d['leave']-d.unrestricted
        rows.append(dict(zip(keys,key),**v,units=len(d),relative=1-v['invariant']/v['balanced'],
          positive=(gain>0).sum(),negative=(gain<0).sum(),unrestricted_relative=1-v['unrestricted']/v['leave'],
          unrestricted_positive=(x>0).sum()))
    return pd.DataFrame(rows)
def recordings(mode,d):
    rows=[];srcs=['things']if mode=='things'else ['5Hz','20Hz']
    idx=layout()
    np.save(d/'layout.npy',idx,allow_pickle=False)
    for source in srcs:
        for j in range(10 if source=='things'else 16):
            data=eeg(source,j)
            for view,x in data.items():
                x=x/np.sqrt(x.shape[2])
                for stage,y in [('first',x),('swapped',np.roll(x,len(x)//2,axis=0))]:
                    z=block(y,idx)
                    z.to_csv(d/f'{source}-{j:02}-{view}-{stage}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
                    rows.append(dict(source=source,unit=j,view=view,stage=stage,**z.mean().to_dict()))
        print('complete',source,flush=True)
    t=pd.DataFrame(rows)
    t.to_csv(d/'unit.csv',index=False)
    x=collect(t,['source','view','stage'])
    x.to_csv(ROOT/f'results/S325/{mode}.csv',index=False)
    print(x[['source','view','stage','ordinary','balanced','invariant','relative','positive','unrestricted_positive']].round(7).to_string(index=False))
    if mode=='speed':
        r=[]
        for source in srcs:
            a=t[(t.view=='post')&(t.stage=='first')&(t.source==source)]
            r.append(dict(source=source,**describe(a.balanced-a.invariant)))
        b=pd.DataFrame(r);b['holm_sign_p']=holm(b.sign_p)
        b.to_csv(ROOT/'results/S325/tests.csv',index=False)
        print(b[['source','positive','negative','holm_sign_p']].to_string(index=False))
if __name__=='__main__':
    mode=sys.argv[1]
    d=BASE/('s325-'+mode);d.mkdir(exist_ok=True)
    (ROOT/'results/S325').mkdir(exist_ok=True)
    if mode=='voice':voice(d)
    elif mode in ('things','speed'):recordings(mode,d)
    else:raise ValueError(mode)

