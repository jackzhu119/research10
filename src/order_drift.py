"""S284-5. Enumerate sensor laws with drift and show why the unit matters."""
from itertools import product
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.special import logsumexp
from scipy.special import comb
from order_library import run
ROOT=Path(__file__).resolve().parents[1]
def policies(y,t):
    # One class per row. Observations are binary, unrelated to a true label.
    p=np.ones_like(y,float)/2
    q=p.copy();q[:,:4]=.125;q[:,4:]=.875
    feedback=q.copy();feedback[:,4:]=.125+.75*y[:,0,None]
    f=np.broadcast_to(.125+.75*t,y.shape)
    for name,law in [('uniform',p),('group-change',q),('feedback',feedback),('position',f)]:
        w=np.prod(np.where(y==1,law,1-law),1)
        np.testing.assert_allclose(w.sum(),1,atol=1.e-12)
        yield name,w
def envelope(p,w):
    # full foresight as to conditional expectations, never actual future data
    f=p*w[:,2]
    for j in (1,0):
        f=np.maximum(f.reshape(-1,16).sum(1),(p*w[:,j]).reshape(len(f)//16,-1).sum(1))
    return f.item()
def check():
    y=np.array(list(product(range(2),repeat=8)))
    t=np.array([0,0,0,1,0,1,1,1])
    v=np.log([[.875,.125],[.125,.875]])
    wealth=np.exp(np.stack([run(v[a],t[None],t[None],2)[0]for a in y]))
    score=v[y,t].sum(1);count=y.sum(1)
    full=np.zeros(len(y))
    for i in range(9):
        m=count==i
        full[m]=.5+.5*np.exp(score[m]-logsumexp(score[m])+np.log(comb(8,i)))
    r=[]
    for name,p in policies(y,t):
        if name!='position':
            np.testing.assert_allclose(p@wealth[:,:,0],1,atol=1.e-12)
            np.testing.assert_allclose(envelope(p,wealth[:,:,0]),1,atol=1.e-12)
        if name=='uniform':np.testing.assert_allclose(p@full,1,atol=1.e-12)
        if name=='group-change':assert p@full>1
        if name=='position':assert p@wealth[:,-1,0]>1
        r.append(dict(law=name,paths=len(p),local=p@wealth[:,-1,0],
                      local_stop=envelope(p,wealth[:,:,0]),full=p@full,iid=p@wealth[:,-1,1]))
    return pd.DataFrame(r)
if __name__=='__main__':
    q=check();print(q)
    q.to_csv(ROOT/'results/S285/drift.csv',index=False)
