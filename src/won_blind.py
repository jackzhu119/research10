"""S531. A four-condition blind measurement and a lattice-completion intervention."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import BASE,tab
from won_markers import original,verify
from waveform_overlap import compatible,partition
from varying_overlap import varying
from gap_prior import gap_score,insertion
from prompt_calibration import calibrate
from rotation_decomposition import save
from typing_packets import digest

OUT=BASE/'s531out'
KEY=BASE/'s531key'
WAVES=BASE/'s531waves'
CASES=['recorded','shared','independent','scramble','completed']
NAMES=['Pz','PZ']


def windows(x,t):
    t=np.asarray(t).reshape(-1)
    if np.min(t)-102<0 or np.max(t)+513>len(x):raise ValueError('waveform support')
    return center(x[t[:,None]+np.arange(-102,513)].astype(np.float64))


def center(a):
    return (a-a[:,:102].mean(1,keepdims=True)).astype(np.float32)


def complete(t):
    """Complete only identifiable grids. Never infer or pass missing roles."""
    bank=[];retained=[];ok=[];first=0
    for v in t:
        p=insertion(v,6)
        ok.append(p is not None)
        u,s=p if p is not None else (v,np.arange(len(v)))
        bank.extend(u)
        retained.extend(s+first)
        first+=len(u)
    a=np.array(bank);b=np.array(retained,int)
    np.testing.assert_array_equal(a[b],t.flatten())
    if np.any(np.diff(a)<=0):raise ValueError('ordering of completed trials')
    return a,b,np.array(ok)


def anonymize(k):
    x,names,t,_=original(k)
    pz,=np.flatnonzero(np.isin(names,NAMES))
    signal=x[:,pz]
    a,ix,ok=complete(t)
    rng=np.random.default_rng([531,k,0])
    actual=windows(signal,t)
    ext=windows(signal,a)
    np.testing.assert_array_equal(actual,ext[ix])
    shared=windows(rng.standard_normal(len(signal)),t)
    z=dict(recorded=actual,shared=shared,independent=center(rng.standard_normal(actual.shape)),
           scramble=rng.permuted(actual,axis=1),completed=ext)
    anonymous={};orders=dict(keep=ix,support=ok,original=t,expanded=a)
    for stream,name in enumerate(CASES):
        p=np.random.default_rng([531,k,stream+1]).permutation(len(z[name]))
        anonymous[name]=z[name][p]
        orders[name]=p
    save(WAVES/f'{k:03d}.npz',**anonymous)
    save(KEY/f'{k:03d}.npz',**orders)


def blinded(x):
    edges=varying(x[:,:,None],compatible(x))
    g,t=partition(len(x),edges)
    score=np.zeros(len(x))
    lead=np.zeros(len(x),bool)
    for j in np.unique(g):
        i=np.flatnonzero(g==j)
        if len(i)<4 or np.any(t[i]<0):continue
        q=i[np.argsort(t[i])]
        z=gap_score(t[q])
        score[q]=z
        if np.sum(z==z.max())==1:lead[q[np.argmax(z)]]=True
    return dict(edges=edges,group=g,time=t,score=score,lead=lead)


def call(k):
    out={}
    with np.load(WAVES/f'{k:03d}.npz')as a:
        for name in CASES:
            z=blinded(a[name])
            for h,v in z.items():out[name+'_'+h]=v
    save(OUT/'blind'/f'{k:03d}.npz',**out)


def projection(x,t):
    """Per-window feature extraction, never using neighboring flash times."""
    p=t.ravel()
    if x.shape[1]!=32:raise ValueError('all sensor baseline')
    bins=np.ceil(np.arange(13)*512/20).astype(int)
    def sample(a,b):return x[p[:,None]+np.arange(a,b)].astype(float).mean(axis=1)
    mu=sample(-102,0)
    z=np.stack([sample(a,b)-mu for a,b in zip(bins,bins[1:])],1)
    return (z-z.mean(2,keepdims=True)).reshape(len(p),-1)


def log_odds(y,feature):
    """Predeclared 1/2 correction in all four cells, no learned thresholds."""
    a=np.sum(y&feature);b=np.sum(y&~feature)
    c=np.sum(~y&feature);d=np.sum(~y&~feature)
    return np.log((a+.5)*(d+.5)/((b+.5)*(c+.5)))


def predict(k):
    x,names,t,labels=original(k)
    y=labels.ravel()
    fold=np.repeat([0,1],len(y)//2)
    X=projection(x,t)
    name=f'{k:03d}.npz'
    v={};weights=[];maximum=0.
    with np.load(KEY/name)as q,np.load(OUT/'blind'/name)as r:
        key=q['keep']
        back=q['expanded']
        for h in CASES:
            for tag in ['score','lead']:
                z=r[h+'_'+tag][np.argsort(q[h])]
                v[h+'_'+tag]=z[key]if h=='completed'else z
        # Stronger than matching the classifier: every retained input array is unchanged.
        np.testing.assert_array_equal(X,projection(x,back)[key])
    wv=np.zeros(len(y));joint=wv.copy();completed=wv.copy();betas=[]
    for f in (0,1):
        tr=fold!=f;held=~tr
        sep=int(np.min(abs(t.ravel()[tr,None]-t.ravel()[None,held])))
        if sep<615:raise ValueError('split overlap')
        w,err=calibrate(X[tr],y[tr])
        weights.append(w);maximum=max(maximum,err)
        beta=log_odds(y[tr],v['recorded_lead'][tr])
        betas.append(beta)
        wv[held]=X[held]@w
        joint[held]=wv[held]+beta*v['recorded_lead'][held]
        completed[held]=wv[held]+beta*v['completed_lead'][held]
    save(OUT/'pred'/name,**v,wave=wv,joint=joint,fixed_joint=completed,weights=np.stack(weights),
                   betas=np.array(betas),error=np.array(maximum),separation=np.array(sep))


def run():
    verify()
    people=range(1,56)
    with ProcessPoolExecutor(3)as pool:
        for method in (anonymize,call,predict):
            for j,_ in enumerate(pool.map(method,people),1):
                if j%20==0:print(method.__name__,j,flush=True)
    tab(531,'inputs',[dict(view=h,**digest(list(p.glob('*.npz'))))for h,p in
            [('unlabelled',WAVES),('orders',KEY),('calls',OUT/'blind')]])
    s=digest(list((OUT/'pred').glob('*.npz')))
    tab(531,'seal',[s]);print(s)


if __name__=='__main__':run()
