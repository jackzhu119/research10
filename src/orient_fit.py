"""S291b. Unlabelled estimation of a line and its polarity on disjoint records."""
import hashlib,sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.linalg as la
from sklearn.covariance import oas
from single_response import data,signal,CORE,VIS,prior
from orientation import interaction,assignment_cells

MODELS=('moment','raw_sign','anatomy','negated','vector','raw_vector','fixed','pre')

def sample(base,k):
    rows={}
    for name,a in data(base,k):
        # Eligibility uses physical design only. Extra nonstandard sessions
        # may have 5 recovered blocks. Exclude them using shape metadata.
        x=a['letters']
        if k==VIS:
            continue_if_nonstandard=name not in valid_records(base)
            if continue_if_nonstandard:continue
        assert x.shape==(5,40)
        if k==VIS:assert (np.sort(x,axis=1)==np.repeat(np.arange(5),8)).all()
        rows[name]=a
    assert len(rows)==(40 if k==CORE else 264)
    return rows

@lru_cache(None)
def valid_records(base):
    files=(base/'s288features').glob('wave-'+VIS+'-*/shape.csv')
    x=pd.concat([pd.read_csv(f,usecols=['person','nominal'])for f in files])
    assert len(x)==286 and x.nominal.sum()==264
    return set(x.loc[x.nominal,'person'])

def ordered(keys,k):
    return sorted(keys,key=lambda name:hashlib.sha256(f'S291b/{k}/{name}'.encode()).digest())
def split(rows,k):
    keys=ordered(rows,k)
    m=20 if k==CORE else 66
    return keys[:m],keys[m:2*m],keys[2*m:]

def inputs(a,view='post'):
    return assignment_cells(a['letters'],signal(a[view]))
def predictability(cells):
    return min(map(len,cells))>=3

def second(cells):
    """Also defined when n=2 in a cell."""
    from orientation import Lmat
    L=Lmat(int(np.sqrt(len(cells))))
    m=np.stack([x.mean(0)for x in cells])
    q=m.T@L@m
    for l,mu,a in zip(L.diagonal(),m,cells,strict=True):
        n=len(a)
        if n<2:raise ValueError('insufficient repeats')
        r=a-mu
        q-=l*(r.T@r)/(n*(n-1))
    return (q+q.T)/2

def train_lines(rows):
    if not rows:raise ValueError('empty')
    A=[];X=[];B=[];U=[]
    for cells in rows:
        Q=second(cells)
        A.append(Q)
        X.extend([z-z.mean(0)for z in cells])
        if predictability(cells):
            m=interaction(cells)
            np.testing.assert_allclose(m.power,Q,rtol=1.e-7,atol=1.e-9)
            B.append(m.vector);U.append(m.raw_vector)
    C,shrink=oas(np.vstack(X),assume_centered=True)
    v,p=la.eigh(np.mean(A,0),C)
    def unit(u):
        w=la.solve(C,u,assume_a='pos')
        n=np.sqrt(w@C@w)
        return w/n if n>0 else 0*w
    return C,p[:,-1],dict(vector=unit(np.mean(B,0)),raw_vector=unit(np.mean(U,0))),dict(
        lambda1=v[-1],lambda2=v[-2],n_line=len(A),n_vector=len(B),shrink=shrink)

def orient(W,slots):
    """No physiological reference needed here."""
    r=[]
    for person,cells in slots:
        if not predictability(cells):continue
        q=interaction([u@W[:,None]for u in cells])
        r.append(dict(person=person,power=q.power[0,0],cubic=q.vector[0],raw=q.raw_vector[0]))
    return pd.DataFrame(r)
def stability(x):
    x=np.asarray(x)
    s=x.sum()
    return dict(n=len(x),mean=x.mean(),median=np.median(x),positive=int((x>0).sum()),negative=int((x<0).sum()),
        sd=x.std(ddof=1),max_abs_fraction=np.max(abs(x))/np.sum(abs(x)),
        leave_one_sign=int(np.sum(np.sign(s-x)==np.sign(s))))
def fit(cells,post,pre,a):
    C,v,models,meta=train_lines(cells)
    p=orient(v,post)
    q=orient(v,pre)
    s=np.sign(p.cubic.sum())
    w=v*s
    u=np.sign(a@(C@v))
    b=np.sign(p.raw.sum())
    models.update(moment=w,raw_sign=b*v,anatomy=u*v,negated=-w,fixed=a,pre=w)
    meta.update(sign_vs_raw=s*b,sign_vs_anatomy=s*u)
    tests=[]
    for name,d in [('post',p),('pre',q)]:
        for key in ('raw','cubic','power'):
            # Express signs against the anatomy-oriented axis only for
            # interpretable reporting, never as an input to estimation.
            tests.append(dict(view=name,kept=key,**stability(d[key].values*(1 if key=='power'else u))))
    values=pd.concat([p.assign(view='post'),q.assign(view='pre')])
    return C,models,meta,tests,values
def run(base):
    dst=base/'s291fits';dst.mkdir(exist_ok=True)
    notes=[];summary=[]
    for k,tag in [(CORE,'core'),(VIS,'pursue')]:
        rows=sample(base,k)
        f,g,t=split(rows,k)
        for name,line,sign in [(tag,f,g),(tag+'_swap',g,f)]:
            assert not (set(line)&set(sign)or set(t)&set(line+sign))
            ac=[inputs(rows[a])for a in line]
            bc=[(b,inputs(rows[b]))for b in sign]
            cc=[(b,inputs(rows[b],'pre'))for b in sign]
            C,models,meta,tests,values=fit(ac,bc,cc,prior())
            assert set(models)==set(MODELS)
            np.savez_compressed(dst/(name+'.npz'),covariance=C,**models,line=np.array(line),sign=np.array(sign),test=np.array(t))
            values.to_csv(dst/(name+'.csv'),index=False)
            summary.append(dict(source=name,**meta))
            notes.extend(dict(source=name,**q)for q in tests)
    pd.DataFrame(summary).to_csv(dst/'lines.csv',index=False)
    pd.DataFrame(notes).to_csv(dst/'moments.csv',index=False)
    print(pd.DataFrame(summary).round(5).to_string(index=False))
    print(pd.DataFrame(notes).query("kept=='cubic'").round(5).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]))
