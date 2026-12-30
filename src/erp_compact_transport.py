"""S422. Schedule correction in the minimal temporal observation space of a linear ERP readout."""
from functools import lru_cache
import time,sys
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from first_order import BASE,LCD,tab
from schedule_transport import inverse,zero_mean,inputs,responses
from held_appliance import pool
from appliance_eeg import center,hit,idx,interval
from rotation_decomposition import save
from bag_boundary import argprob
from noise_pretraining import newton

OUT=BASE/'s422out'
HOME=BASE/'s422features'
MODES=('real','clock','disjoint','colored','anisotropic')
BASIS=('unmodified','all','contrast')
ANISO=np.logspace(0,1,31)


@lru_cache(None)
def time_basis():
    H=np.zeros((12,400));H[:,:100]=-.01
    for j in range(12):H[j,100+j*25:125+j*25]=.04
    L=np.linalg.qr(H.T,mode='reduced')[0].T
    R=H@L.T
    np.testing.assert_allclose(R@L,H,atol=1.e-12)
    np.testing.assert_allclose(L@L.T,np.eye(12),atol=1.e-12)
    return H,L,R


def compressed(t,u,k):
    r=len(t)//k
    assert np.all(np.bincount(u)==r)
    h,L,R=time_basis()
    # Compressed design directly, without a dense 400K by 400K covariance.
    n=int(t[-1])+400
    Z=np.zeros((k,len(L),n))
    for tick,c in zip(t,u):Z[c,:,tick:tick+400]+=L
    z=Z.reshape(k*len(L),n)/np.sqrt(r)
    return z@z.T


def checks():
    H,L,R=time_basis()
    rng=np.random.default_rng(422)
    records=[]
    for k in [4,6]:
        u=np.concatenate([rng.permutation(k)for i in range(10)])
        t=np.r_[0,np.cumsum(rng.integers(48,90,len(u)-1))]
        C=compressed(t,u,k)
        rows=u[:,None]*400+np.arange(400)
        cols=t[:,None]+np.arange(400)
        P=coo_matrix((np.ones(u.size*400)/np.sqrt(10),(rows.ravel(),cols.ravel())),shape=(k*400,int(t.max())+400)).tocsr()
        A=(P.T@np.kron(np.eye(k),L.T)).T
        gram=abs(C-A@A.T).max()
        B=rng.normal(size=(12,31))
        B-=B.mean(-1,keepdims=True)
        w=R.T@B;J=zero_mean(k)
        V=np.kron(J,np.eye(12))
        for sigma in (np.ones(31),ANISO):
            a=w*sigma
            b=A.reshape(k,12,-1)
            U=np.einsum('kdu,dc->kuc',b,a).reshape(k,-1)
            actual=J@(U@U.T)@J.T
            S=score_covariance(V@C@V.T,a)
            err=np.max(abs(S-actual))/np.max(abs(actual))
            assert gram<1.e-10 and err<1.e-10
            X=rng.normal(size=(k,400,31))
            z=responses(X,B.ravel())
            val=((L@X)*w).sum((1,2))
            parity=np.max(abs(val-z))
            assert parity<1.e-9
            records.append(dict(k=k,anisotropic=int(sigma.max()>1.),gram=gram,score_covariance=err,anchor=parity))
    tab(422,'parity',records)


def score_covariance(C,w):
    """C indexes item-contrast and temporal mode, w indexes temporal mode and sensor."""
    d=len(w)
    n=len(C)//d
    return np.einsum('iajb,ab->ij',C.reshape(n,d,n,d),w@w.T)


def quadratic(Y):
    """A fixed time-quadratic, sensor-rotation-invariant readout without candidate offsets."""
    k,d,ch=Y.shape
    a=Y/np.sqrt(np.mean(Y**2))
    own=a@a.transpose(0,2,1)/ch
    shared=a@a.sum(0).T/ch/k
    i,j=np.triu_indices(d)
    F=np.concatenate([own[:,i,j],shared.reshape(k,-1)],axis=1)
    return F-F.mean(0)


def item(f,j,compare=False):
    H,L,R=time_basis()
    k=f.k;J=zero_mean(k)
    V=np.kron(J,np.eye(12))
    ids,t,signals=inputs(f,j)
    signals['anisotropic']=signals['clock']*ANISO
    with np.load(BASE/'s387out'/f.g/'weights.npz')as a:w0=a[str(f.person)]
    B=center(w0.reshape(12,31))
    w=R.T@B
    start=time.perf_counter()
    C=compressed(t,ids,k)
    G=V@C@V.T
    elapsed=time.perf_counter()-start
    ops={};stats={}
    for key,T in [('all',C),('contrast',G),('scalar',score_covariance(G,w)),
                  ('known_spatial',score_covariance(G,w*ANISO))]:
        tic=time.perf_counter()
        func,r=inverse(T)
        stats.update({key+'_'+tag:r[tag]for tag in ('rank','dimension','minimum','condition','residual')if tag in r})
        stats[key+'_seconds']=time.perf_counter()-tic
        if not func:return dict(**stats,valid=0)
        ops[key]=func
    scores=[];U=[];err=0
    for kind in MODES:
        X=signals[kind]
        a=L@X
        x=a.reshape(k*12,31)
        full=ops['all'](x).reshape(k,12,31)
        contrast=(V.T@ops['contrast'](V@x)).reshape(k,12,31)
        Bins=np.stack([a,full,contrast])
        scalar=(Bins*w).sum((2,3))
        raw=scalar[0]
        ref=responses(X,w0)
        err=max(err,np.max(abs(ref-raw))/max(1,np.max(abs(ref))))
        assert err<1e-8
        y=J@raw[:,None]
        single=J.T@ops['scalar'](y)
        known=J.T@ops['known_spatial'](y)
        scores.append(np.concatenate([scalar,single.T,known.T],axis=0))
        U.append(np.stack([quadratic(q)for q in Bins]))
    return dict(**stats,valid=1,compression=elapsed,parity=err,scores=np.stack(scores),
                X=np.stack(U).astype('float32'),first=int(ids[0]),last=int(ids[-1]),cue=f.cue-1,index=j)


def run():
    frames,p,y,fold=pool('LCD')
    HOME.mkdir(exist_ok=True)
    for i,f in enumerate(frames):
        path=HOME/('%04d.npz'%i)
        if path.exists():continue
        d=item(f,i)
        save(path,**d)
        if i%400==0:print('compressed',i,d['valid'],flush=True)


def solve():
    OUT.mkdir(exist_ok=True)
    fr,p,y,fold=pool('LCD')
    valid=[];stats=[];X=[];Y=[];first=[];last=[]
    for j,f in enumerate(fr):
        with np.load(HOME/('%04d.npz'%j))as a:d=dict(a)
        if d['valid']:
            assert d.pop('index')==j and d.pop('cue')==y[j]
            first.append(int(d.pop('first')));last.append(int(d.pop('last')))
            X.append(d.pop('X'));Y.append(d.pop('scores'));valid.append(j)
        stats.append({k:v.item()for k,v in d.items()})
    rec=pd.DataFrame(stats)
    rec.to_csv(OUT/'checks.csv',index=False)
    diag=[]
    for field in rec:
        r=rec[field].dropna()
        diag.append(dict(field=field,n=len(r),low=r.min(),median=r.median(),high=r.max(),mean=r.mean()))
    tab(422,'cost',diag)
    ix=np.array(valid)
    assert np.array_equal(first,y[ix])
    X=np.stack(X);Y=np.stack(Y)
    # Compare identical individual score decisions with and without full S409 transport.
    z=pd.read_csv(BASE/'s409derived/LCD_hits.csv').set_index('number').loc[ix]
    rows=[]
    meta=dict(person=p[ix],g=[fr[j].g for j in ix],id=ix)
    for i,mode in enumerate(MODES):
        df={}
        for j,key in enumerate([*BASIS,'scalar','known_spatial']):
            if key=='known_spatial'and mode!='anisotropic':continue
            h=Y[:,i,j]
            df[key]=np.array([argprob(v)[u] for v,u in zip(h,y[ix])])
        if mode in ('real','clock','disjoint','colored'):
            assert np.allclose(df['unmodified'],z[mode+'_before__linear__cue'])
            if mode!='disjoint':df['raw_transport']=z[mode+'_after__linear__cue'].to_numpy()
        rows.append(pd.DataFrame(dict(**meta,mode=mode,observer='personal',target='cue',**df)))
        for target,labels in [('first',np.array(first)),('last',np.array(last))]:
            results={}
            for j,base in enumerate(BASIS):
                A=X[:,i,j].astype(float)
                if base=='contrast':A=A[:,:,:78]
                B=np.full(A.shape[:2],np.nan)
                for fold_id in range(5):
                    tr=fold[ix]!=fold_id
                    assert not set(p[ix][tr])&set(p[ix][~tr])
                    s=np.sqrt((A[tr]*A[tr]).mean((0,1)))
                    assert np.all(s>0)
                    m=newton(A[tr]/s,labels[tr])/s
                    B[~tr]=A[~tr]@m
                assert np.isfinite(B).all()
                results[base]=hit(B,labels)
            rows.append(pd.DataFrame(dict(**meta,mode=mode,observer='quadratic',target=target,**results)))
        print('fitted',mode,flush=True)
    d=pd.concat(rows,ignore_index=True)
    d.to_csv(OUT/'scores.csv',index=False)
    out=[];effects=[]
    for g in [*LCD,'LCD']:
        h=d if g=='LCD'else d[d.g==g]
        for (mode,obs,target),z in h.groupby(['mode','observer','target']):
            a=z.groupby(['g','person'])[d.columns[6:].tolist()].mean().dropna(axis=1,how='all')
            info=dict(g=g,distribution=mode,model=obs,task=target,people=len(a),trials=len(z))
            ii=idx(g,a.index.get_level_values('g'),seed=422)
            for k in a:
                out.append(dict(**info,representation=k,**interval(a[k].to_numpy(),ii)))
                for r in ('unmodified','raw_transport'):
                    if r not in a or k==r:continue
                    v=(a[k]-a[r]).to_numpy()
                    effects.append(dict(**info,representation=k,reference=r,**interval(v,ii)))
    tab(422,'utility',out);tab(422,'changes',effects)
    print(pd.DataFrame(out).query("g=='LCD'").pivot(index=['distribution','model','task'],
                                 columns='representation',values='estimate').round(5).to_string())


if __name__=='__main__':
    for cmd in sys.argv[1:]:
        {'checks':checks,'run':run,'solve':solve}[cmd]()
