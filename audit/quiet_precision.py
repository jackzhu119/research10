"""S684. Same-cue exact test and donor-and-recipient bootstrap.
All directions originally reported in S682/683 are included, without screening.
"""
import numpy as np,pandas as pd
from scipy.special import expit
from concurrent.futures import ProcessPoolExecutor
from quiet_transfer import check,combos,study,path,labels,donors,BASE,ROOT,tab,save
from quiet_risk import rates,brier,ErrorCurve
from prompt_rank import exact_auc,interval
from rest_compare import holm

OUT=BASE/'s684boot'
B=10000


def dataset(g,h,m):
    q=[];errors=[];y=[];s=[];v=[];b=[]
    for k in study(g):
        with np.load(path(g,h,m,k))as z:
            bits=z['quiet'];p=z['task'];pred=z['predictions']
        a=labels(g,k)
        q.append(bits);errors.append(rates(a,p));y.append(a[0]);s.append(int(a[0]!=p[0]))
        v.append(pred[0]);b.append(pred[1])
    return tuple(map(np.asarray,(q,errors,y,s,v,b)))


def grouped(w,q,e):
    """Simultaneous grouped logistic maximum likelihood for multinomial samples."""
    x=(2*q.sum(1)/q.shape[1]-1)[:,None]*np.array([1.,-1.])
    u=2*np.arange(q.shape[1]+1)/q.shape[1]-1.
    ix=q.sum(1).astype(int)
    incidence=np.eye(len(u))[ix]
    weight=(w@incidence)/w.sum(1,keepdims=True)
    # Right and left are both used once per donor.
    base=(w@e)/w.sum(1,keepdims=True)
    cross=(w@(e*x).sum(1))/w.sum(1)
    t=np.zeros((len(w),3))
    for j in range(50):
        p=expit(t[:,0,None]+t[:,2,None]*u)
        r=expit(t[:,1,None]-t[:,2,None]*u)
        g=np.column_stack([base[:,0]-(weight*p).sum(1),base[:,1]-(weight*r).sum(1),
                           cross-(weight*(p-r))@u])
        if np.max(abs(g))<5.e-13:return t,base
        a=weight*p*(1-p)
        b=weight*r*(1-r)
        h=np.zeros((len(t),3,3))
        h[:,0,0]=a.sum(1);h[:,1,1]=b.sum(1)
        h[:,0,2]=h[:,2,0]=a@u
        h[:,1,2]=h[:,2,1]=-(b@u)
        h[:,2,2]=(a+b)@(u*u)
        t+=np.linalg.solve(h,g[:,:,None])[:,:,0]
    raise ArithmeticError('Donor bootstrap failed to converge')


def draw(source,target):
    rng=np.random.default_rng(684)
    q,e=np.concatenate([a[0]for a in source]),np.concatenate([a[1]for a in source])
    noise=np.concatenate([rng.multinomial(len(a[0]),np.full(len(a[0]),1/len(a[0])),B)for a in source],1)
    w=np.vstack([np.ones(len(q),int),noise])
    t,b=grouped(w,q,e)
    for j in [0,1,17,B]:
        i=np.repeat(np.arange(len(q)),w[j])
        gold=ErrorCurve.fit(q[i],e[i])
        np.testing.assert_allclose(t[j],[gold.left,gold.right,gold.slope],atol=1.e-9,rtol=0)
    qt,et,cue,err,original,base=target
    x=(2*qt.sum(1)/qt.shape[1]-1)[:,None]*np.array([1.,-1.])
    p=expit(t[:,None,:2]+x*t[:,None,2,None])
    np.testing.assert_allclose(p[0],original,atol=1e-10,rtol=0)
    np.testing.assert_allclose(np.tile(b[0],(len(qt),1)),base,atol=1e-10,rtol=0)
    m=len(qt)
    wt=np.vstack([np.ones(m),rng.multinomial(m,np.full(m,1/m),B)])/m
    first=brier(b[:,cue],err)-brier(p[:,np.arange(m),cue],err)
    full=(brier(b[:,None,:],et)-brier(p,et)).mean(-1)
    return t,(first*wt).sum(1),(full*wt).sum(1)


def compute(v):
    g,h,m=v
    a=dataset(*v)
    q,e,cue,err,_,_=a
    score=np.count_nonzero(q!=cue[:,None],axis=1)
    info=dict(panel=g,head=h,route=m)
    n=682 if m=='raw'else 683
    orig=pd.read_csv(ROOT/f'results/S{n}/workload.csv').set_index(list(info)).loc[v]
    r=exact_auc(cue,err,score)
    lo,hi=interval(cue,err,score)
    assert r['pairs']==orig.same_side_pairs and abs(r['auc']-orig.same_side_auc)<1e-12
    sources=[dataset(b,h,m)for b in donors(g)]
    t,x,y=draw(sources,a)
    save(OUT/f'{g}_{h}_{m}.npz',first=x[1:],full=y[1:],coefficients=t[1:])
    w=[]
    s=pd.read_csv(ROOT/f'results/S{n}/primary.csv').set_index([*info,'endpoint'])
    for end,samples in [('first',x),('full',y)]:
        z=s.loc[(*v,end)]
        assert abs(samples[0]-z['mean'])<1e-11
        low,high=np.quantile(samples[1:],[.025,.975])
        w.append(dict(**info,endpoint=end,people=len(q),donors=sum(len(a[0])for a in sources),
                   draws=B,mean=samples[0],lo=low,hi=high,conditional_lo=z.lo,conditional_hi=z.hi))
    return dict(**info,people=len(q),**r,lo=lo,hi=hi),w


def main():
    check()
    with ProcessPoolExecutor(3)as pool:results=list(pool.map(compute,list(combos())))
    d=pd.DataFrame([r for r,_ in results])
    d['holm']=holm(d.p)
    assert len(d)==18
    tab(684,'rank',d)
    tab(684,'uncertainty',[v for _,w in results for v in w])
    print(d[['panel','head','route','auc','lo','hi','p','holm']].round(5).to_string(index=False))


if __name__=='__main__':main()
