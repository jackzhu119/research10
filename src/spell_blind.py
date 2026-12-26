"""S292b. Blind multiview decoder for a single spelling selection."""
from pathlib import Path
from dataclasses import dataclass,replace
import sys,re
import numpy as np
import scipy.linalg as la
import pandas as pd
from sklearn.covariance import oas
from scipy.special import softmax,logsumexp
from multiview import group_residual,spell_contrast,spell_parts,gram
from response_pairs import STUDIES,anchor,car,bank
from response_moment import leading

@dataclass(frozen=True)
class Design:
    B:np.ndarray
    g:np.ndarray
    size:np.ndarray
    code:np.ndarray
    two:object
    three:object
def make(base):
    d={}
    for k,u in bank(base,'spell17').items():
        B=u.B.astype(float);size=B.sum(1)
        np.testing.assert_array_equal(u.g==21,size==12)
        d[k]=Design(B,u.g,size,group_residual(B,size),spell_contrast(B,2),spell_contrast(B,3))
    return d
def sensor_view(y,names,sites):
    if sites is None:return car(y,names)
    if len(set(sites))!=len(sites):raise ValueError('duplicate site')
    ix=[list(names).index(s)for s in sites]
    t=y[...,ix].astype(float)
    if t.shape[-2]!=7 or not np.isfinite(t).all():raise ValueError('signal shape')
    return (t-t.mean(-1,keepdims=True)).reshape(*t.shape[:-2],-1)

def source(base,key,book,view='post',audit=None,sites=None):
    assert view in ('post','pre')and key in ('spell17','spell18')
    paths=sorted((base/'s283features').glob('wave-'+STUDIES[key]+'-*/*.npz'))
    ids=[];tags=[];x=[];skips=0;gap=999999
    for f in paths:
        person,h,run=map(int,re.fullmatch(r'w(\d+)-(\d+)-(\d+)',f.stem).groups())
        with np.load(f,allow_pickle=False)as z:
            assert not set(z.files).intersection(('choice','target','symbol','labels'))
            y=sensor_view(z[view],z['channels'],sites)
            for i in range(7):
                tag=f'P{(run*7+i)%50:02}';a=book[tag]
                np.testing.assert_array_equal(a.g,z['groups'][i])
                if not z['keep'][i,-1].all():
                    skips+=1;continue
                v=z['marker'][i]
                local=999999
                for order in (2,3):
                    ix=spell_parts(order)
                    local=min(local,min(v[b.start]-v[a.stop-1]for a,b in zip(ix,ix[1:])))
                gap=min(gap,local)
                if audit is not None:audit.append((local,float(np.median(np.diff(v)))))
                x.append(y[i]);tags.append(tag);ids.append((person,h,run*7+i))
    assert len(ids)==len(set(ids))and len(ids)+skips==(2394 if key=='spell17'else 2520)
    # Inter-view factorization is required only during training.
    # Evaluation scores a single, undivided stimulus sequence.
    if key=='spell17' and gap<850:raise ValueError('window overlap during training')
    print(key,view,len(ids),skips,gap,flush=True)
    return ids,np.array(tags),np.stack(x)

def project(x,tags,book):
    a=np.empty_like(x)
    for key in set(tags):
        keep=np.flatnonzero(tags==key)
        a[keep]=group_residual(x[keep].transpose(1,0,2),book[key].size).transpose(1,0,2)
    return a
def averaged(t):
    p=np.ones_like(t.weights)
    return replace(t,weights=p/np.sqrt(p@gram(t.units)@p))
def bilinear(x,tags,book,uniform=False):
    a=np.zeros((x.shape[2],)*2);z=np.zeros(x.shape[2])
    for key,v in zip(tags,x,strict=True):
        u=book[key];w=averaged(u.two)if uniform else u.two
        a+=w.cross([v[j]for j in spell_parts(2)])
        if not uniform:z+=u.three.trace([v[j]for j in spell_parts(3)])
    return a/len(x),z/len(x)
def polarity(y,tags,book,w,uniform=False):
    r=[]
    for k,x in zip(tags,y,strict=True):
        h=book[k].three
        if uniform:h=averaged(h)
        q=x@w
        r.append(h.scalar([q[j]for j in spell_parts(3)]))
    return np.array(r)
def oid(Z):return oas(Z.reshape(-1,Z.shape[-1]),assume_centered=True)[0]
def line_fit(raw,tags,training,book,prior=None):
    tags0=tags[training]
    x=raw[training];y=raw[~training]
    C=oid(project(x,tags0,book))
    a=anchor()if prior is None else prior;u={};r={};m=[]
    for uniform,key in [(False,'full'),(True,'average')]:
        M,b=bilinear(x,tags0,book,uniform)
        axis=leading(M,C,a)
        z=polarity(y,tags[~training],book,axis.vector,uniform)
        r[key]=z
        sign=np.sign(z.sum())
        u[key]=axis.vector*sign
        if not uniform:
            u.update(anatomy=axis.vector,trace=la.solve(C,b,assume_a='pos'),pre=u[key],rotation=u[key])
        m.append(dict(model=key,n=len(z),eigen1=axis.eigenvalue,eigen2=axis.second,anatomy_polarity=axis.polarity,
            sign_vs_anatomy=sign,third_mean=z.mean(),third_median=np.median(z),third_sd=z.std(ddof=1),
            frac_positive=(z>0).mean(),max_weight=np.max(np.abs(z))/np.abs(z).sum()))
    return C,u,m,r
def proportions(X,groups):
    """Group means and within-group pooled noise, before any display projection."""
    p=X.shape[-1]
    a=X[groups==21];b=X[groups==22]
    vec=a.mean(0)-b.mean(0)
    C=oid(np.concatenate((a-a.mean(0),b-b.mean(0))))
    return la.solve(C,vec,assume_a='pos'),vec
def latent(S,norm,C,w,steps=100):
    """Gaussian likelihood, common covariance held fixed. No physiology in start selection."""
    def scores(b):
        return S@b-.5*(b@C@b)*norm
    def obj(a):return float(logsumexp(a,axis=1).mean()-np.log(a.shape[1]))
    def one(w):
        b=w.copy();a=scores(b);j=obj(a)
        record=[j]
        for i in range(steps):
            p=softmax(a,axis=1)
            h=np.einsum('ij,ijk->k',p,S)/(p*norm).sum()
            b=la.solve(C,h,assume_a='pos')
            a=scores(b);k=obj(a)
            if k<j-1.e-9:raise ArithmeticError('EM monotonicity')
            record.append(k)
            if k-j<=1.e-10*(1+abs(j)):break
            j=k
        return b,record
    init=w/np.sqrt(w@C@w)
    plus,p=one(init);minus,m=one(-init)
    return (plus if p[-1]>=m[-1]else minus),dict(plus=p[-1],minus=m[-1],updates_plus=len(p)-1,updates_minus=len(m)-1)
def blind(base):
    book=make(base)
    ids,tags,x=source(base,'spell17',book)
    subj=np.array([r[0]for r in ids]);people=np.unique(subj)
    assert len(people)==13
    first=np.isin(subj,people[:7])
    out=base/'s292fits';out.mkdir(exist_ok=True)
    info=[];q=[];u={}
    for tag,flag in [('main',first),('swap',~first)]:
        R,v,a,z=line_fit(x,tags,flag,book)
        if tag=='main':u.update(v);ref=R
        else:u['swap']=v['full']
        for row in a:
            r=z[row['model']]
            y=pd.DataFrame(dict(person=subj[~flag],third=r))
            y['model']=row['model'];y['source']=tag;q.append(y)
            s=y.groupby('person').third.sum()
            info.append(dict(source=tag,people=len(s),positive_people=int((s>0).sum()),
                loo_match=int((np.sign(r.sum()-s)==np.sign(r.sum())).sum()),**row))
    h=np.stack([book[k].g for k in tags]);u['llp'],vec=proportions(x,h)
    xx=x.copy()
    xx[h==21]-=vec;xx[h==22]+=vec
    u['stress_llp'],delta=proportions(xx,h)
    np.testing.assert_allclose(u['llp'],-u['stress_llp'],atol=1.e-9)
    X=project(x,tags,book)
    er=np.max(abs(X-project(xx,tags,book)))
    assert er<1.e-9
    del xx
    C=oid(X)
    codes=np.stack([book[k].code for k in tags])
    S=codes.transpose(0,2,1)@X
    u['em'],audit=latent(S,np.sum(codes**2,axis=1),C,u['anatomy'])
    u['fixed']=anchor()
    a=pd.DataFrame(info);a.to_csv(out/'calibration.csv',index=False)
    print(a.round(6).to_string(index=False))
    det=dict(**audit,max_projection_error=er,n=len(tags))
    pd.DataFrame([det]).to_csv(out/'diagnostic.csv',index=False)
    pd.concat(q).to_csv(out/'moments.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(det)
    np.savez_compressed(out/'fit.npz',**u,covariance=C,line_covariance=ref)
if __name__=='__main__':blind(Path(sys.argv[1]))
