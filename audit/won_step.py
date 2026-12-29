"""Secondary reconstruction of the public SWLDA procedure. Not MATLAB parity.
Source hashes are recorded in catalog/won_keyboard_reference.tsv.
"""
import numpy as np,pandas as pd
from scipy.linalg import solve
from scipy.special import stdtr
import sys
from keyboard_predict import (BASE,ROOT,tab,material,read,join,flashroles,save,PRED,inventory,predict,Z)


def fit(x,target,examine=False):
    """OLS with intercept and partial F tests, using sufficient cross-products."""
    y=target.astype(float)*2-1
    assert set(y)=={-1,1}
    n,d=x.shape
    a=x-x.mean(0);b=y-y.mean()
    gram=a.T@a;rhs=a.T@b;sum2=b@b
    active=[];seen=set();moves=0
    while True:
        sig=tuple(sorted(active))
        if sig in seen:raise ArithmeticError('stepwise cycle')
        seen.add(sig)
        k=len(active)
        out=np.setdiff1d(np.arange(d),active).astype(int)
        w=np.zeros(d);p=np.zeros(d)
        rss=sum2
        rr=rhs[out];sq=gram.diagonal()[out]
        if k:
            s=gram[np.ix_(active,active)]
            inv=solve(s,np.eye(k),assume_a='pos')
            w[active]=inv@rhs[active]
            rss-=w[active]@rhs[active]
            t=abs(w[active])/np.sqrt(inv.diagonal()*(rss/(n-1-k)))
            p[active]=2*stdtr(n-1-k,-t)
            sub=gram[np.ix_(active,out)]
            rr=rr-w[active]@sub
            sq=sq-((inv@sub)*sub).sum(0)
        if not len(out):
            if k and p[active].max()>.1:
                active.pop(int(p[active].argmax()));moves+=1
                continue
            break
        assert np.min(sq)>0 and rss>0
        w[out]=rr/sq
        value=rss-rr**2/sq
        assert value.min()>0
        t=abs(rr)/np.sqrt(sq*value/(n-2-k))
        p[out]=2*stdtr(n-2-k,-t)
        add=out[p[out].argmin()]
        if p[add]<.08:active.append(int(add))
        elif k and p[active].max()>.1:active.pop(int(p[active].argmax()))
        else:break
        moves+=1
    use=active if k<=60 else p.argsort(kind='stable')[:60].tolist()
    intercept=float(y.mean()-x[:,active].mean(0)@w[active])if k else float(y.mean())
    if examine:
        # Refit active coefficients using the original design matrix and QR/SVD.
        design=np.column_stack([np.ones(n),x[:,active]])
        fitted=np.linalg.lstsq(design,y,rcond=None)[0]
        np.testing.assert_allclose(np.r_[intercept,w[active]],fitted,atol=1.e-8)
    final=np.zeros_like(w);final[use]=w[use]
    return final,intercept,dict(active=k,used=len(use),moves=moves)


def one(i):
    values=[];labels=[];records={}
    for v in range(6,12):
        k=join('won',i,v);q=material(Z,k)
        x=read(Z/'secondary'/k)['features']
        records[k]=(q,x)
        if v<8:
            assert q['train'].all()
            values.append(x.reshape(-1,x.shape[-1]))
            labels.append(flashroles(q).ravel())
    x=np.concatenate(values);y=np.concatenate(labels)
    assert x.shape==(1800,384)and y.sum()==300
    w,b,meta=fit(x,y,True)
    for k,(q,x)in records.items():
        if not q['train'].any():
            out=predict('step',q,w,b,x)
            save(PRED['step']/k,**out,**meta)
    return meta


if __name__=='__main__':
    inventory('won')
    rows=[]
    for i in range(1,56):
        rows.append(one(i))
        if i%10==0:print('port',i,flush=True)
    d=pd.DataFrame(rows)
    tab(624,'step_fit',d.describe().reset_index())
    inventory('step',True)
