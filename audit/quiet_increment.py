"""S792. Foreign-study test of fresh quiet-check information beyond recent errors.

Usage: run 'freeze' first, then 'score'. Outcomes from earlier work are
already known. No result here is a prospectively registered endpoint.
"""
import numpy as np
import pandas as pd
import sys
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest
from layout_readout import paired,correct
from quiet_risk import disagreement

STUDIES=('WBCIC_2C','OpenBMI')
HEADS=('tangent','csp')
FOLDER=BASE/'s792cross'
EPS=1.e-12

def data(panel):
    v=739 if panel==STUDIES[0]else 743
    records=[]
    for tag,key,name in [('forecast','seal',panel),('results','readout',panel if v==739 else 'trial')]:
        f=BASE/f's{v}{tag}'/(name+'.npz')
        a=pd.read_csv(ROOT/f'results/S{v}/{key}.csv')
        if v==739:a=a[a.panel==panel]
        assert len(a)==1 and all(a.iloc[0][k]==x for k,x in digest([f]).items())
        with np.load(f)as z:records.append(dict(z))
    q,w=records
    assert tuple(q['heads'])==HEADS
    quiet=q['quiet'][:,[0,-1]]
    b=(quiet>0).astype(int)
    assert b.shape==((41 if v==739 else 53),2,2,10)
    e=w['error'if v==739 else 'errors'][:,[0,-1]]
    assert e.shape==b.shape[:3]+(2,)and e.min()>=0 and e.max()<=1
    k=np.stack([b.mean(-1),1-b.mean(-1)],-1)
    np.testing.assert_allclose(k.reshape(-1,2),[disagreement(t)for t in b.reshape(-1,10)])
    h=e[:,0]
    x=np.stack([np.ones_like(h),h,h[:,:,::-1],k[:,0],k[:,1]],axis=-1)
    # the full history and new bits are inputs, never the final task metrics
    return x,e[:,1].copy()

def training(x,y):
    w=np.zeros((2,2,5));errors=[]
    for h in range(2):
        t=y[:,h].ravel()
        for l,k in enumerate([4,5]):
            a=x[:,h,:,:k].reshape(-1,k)
            beta,_,rank,_=np.linalg.lstsq(a,t,rcond=None)
            assert rank==k
            extra=np.linalg.solve(a.T@a,a.T@t)
            np.testing.assert_allclose(beta,extra,atol=1.e-11,rtol=0)
            errors.append(abs(beta-extra).max())
            w[l,h,:k]=beta
    return w,max(errors)

def predict(x,w):
    # people x head x cue x feature vs [draws x] regime x head x feature
    return (x[None,:]*w[...,None,:,None,:]).sum(-1).clip(0,1)

def seal():
    return digest([FOLDER/(t+'.npz')for t in STUDIES])

def freeze():
    rows=[]
    for train,test in [STUDIES,STUDIES[::-1]]:
        x,y=data(train);z=data(test)[0]
        w,check=training(x,y)
        p=predict(z,w)
        assert p.shape==(2,len(z),2,2)
        u=z.copy();u[...,4]=.5
        np.testing.assert_array_equal(p[0],predict(u,w)[0])
        np.testing.assert_allclose(p[:,:,:,::-1],predict(z[:,:,::-1],w),atol=1e-14)
        save(FOLDER/(test+'.npz'),coefficient=w,predictions=p)
        for r in range(2):
            for h in range(2):
                rows.append(dict(train=train,test=test,n_train=len(x),n_test=len(z),head=HEADS[h],
                   method=['prior','additional'][r],max_solver_diff=check,
                   **dict(zip(['constant','past','opposite','old_quiet','new_quiet'],w[r,h]))))
    tab(792,'coefficient',rows);tab(792,'seal',[seal()])
    print('locked both transferred forecasts',seal())

def losses(p,y):
    # Expected trial loss, directional and level decomposition and expected
    # observed error rate if prioritizing the nominated cue alone.
    selected=(p>=p.max(-1,keepdims=True)-EPS).astype(float)
    selected/=selected.sum(-1,keepdims=True)
    b=(y*(1-p)**2+(1-y)*p**2).mean(-1)
    gain=(selected*y).sum(-1)
    level=(p-y).mean(-1)**2
    direction=((p-y)[...,0]-(p-y)[...,1])**2/4
    np.testing.assert_allclose(b,level+direction+(y*(1-y)).mean(-1),atol=2.e-15,rtol=0)
    return np.stack([b,gain,level,direction],axis=-1)

def diffs(s):
    return (s[...,1,:,:,:]-s[...,0,:,:,:])*np.array([-1.,1.,-1.,-1.])

def refit(x,y,z,t):
    rng=np.random.default_rng(792)
    draws=[]
    # resample participants jointly over both cues and both heads
    mat=np.einsum('nhci,nhcj->nhij',x,x).reshape(len(x),-1)
    vec=np.einsum('nhci,nhc->nhi',x,y).reshape(len(x),-1)
    for _ in range(40):
        n=250
        d=rng.multinomial(len(x),np.full(len(x),1/len(x)),n)
        m=(d@mat).reshape(n,2,5,5)
        r=(d@vec).reshape(n,2,5,1)
        w=np.zeros((n,2,2,5))
        for l,k in enumerate([4,5]):w[:,l,:,:k]=np.linalg.solve(m[:,:,:k,:k],r[:,:,:k])[:,:,:,0]
        if not draws:
            for j in range(5):
                ix=np.repeat(np.arange(len(x)),d[j])
                np.testing.assert_allclose(w[j],training(x[ix],y[ix])[0],atol=1e-10,rtol=0)
        p=predict(z,w)
        s=diffs(losses(p,t)).mean(-2)
        ix=rng.integers(len(z),size=(n,len(z)))
        draws.append(s[np.arange(n)[:,None],ix].mean(1))
    return np.concatenate(draws)

def score():
    assert seal()==pd.read_csv(ROOT/'results/S792/seal.csv').iloc[0].to_dict()
    tests=[];detail=[]
    for train,test in [STUDIES,STUDIES[::-1]]:
        x,y=data(train);z,t=data(test)
        with np.load(FOLDER/(test+'.npz'))as f:
            p=f['predictions'];w=f['coefficient']
        np.testing.assert_array_equal(p,predict(z,w))
        np.testing.assert_allclose(w,training(x,y)[0])
        s=losses(p,t)
        delta=diffs(s)
        np.testing.assert_allclose(delta[:,:,0],delta[:,:,2]+delta[:,:,3],atol=2.e-15,rtol=0)
        draws=refit(x,y,z,t)
        for j,key in enumerate(['brier_gain','nomination_gain']):
            lo,hi=np.quantile(draws[:,j],[.025,.975])
            tests.append(dict(donors=train,recipient=test,metric=key,history=s[0,:,:,j].mean(),
                              expanded=s[1,:,:,j].mean(),**paired(delta[:,:,j].mean(1),792),
                              joint_lo=lo,joint_hi=hi))
        for h,idx in zip((*HEADS,'both'),[slice(1),slice(1,2),slice(2)]):
            a=losses(z[:,:,:,1],t)[:,idx]
            d=delta[:,idx].mean((0,1))
            detail.append(dict(recipient=test,head=h,n=len(z),prior_raw_brier=a[:,:,0].mean(),
               prior_raw_yield=a[:,:,1].mean(),uniform_yield=t[:,idx].mean(),
               history_brier=s[0,:,idx,0].mean(),expanded_brier=s[1,:,idx,0].mean(),
               history_yield=s[0,:,idx,1].mean(),expanded_yield=s[1,:,idx,1].mean(),
               brier_gain=d[0],nomination_gain=d[1],level_gain=d[2],direction_gain=d[3]))
        save(FOLDER/(test+'_evaluation.npz'),losses=s,boot=draws)
    correct(tests)
    tab(792,'primary',tests);tab(792,'details',detail)
    print(pd.DataFrame(tests).round(7).to_string(index=False))
    print(pd.DataFrame(detail).query('head=="both"').round(6).to_string(index=False))

if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
