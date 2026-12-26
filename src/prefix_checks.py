"""Enumerate reserved outgoing orders and two-bit choices without using exposure code."""
from itertools import product
from collections import Counter
import numpy as np
import pandas as pd
from prefix_pairs import ROOT,menu,overlap

def sequences():
    # r=2: 3 distinct row orders, each ends C. Starting root C0.
    rows=[(1,0,0,1),(0,1,0,1),(0,0,1,1)]
    for z in product(rows,repeat=4):
        u=2;hist=[u];n=[0]*4
        for j in range(16):
            C=z[u][n[u]];n[u]+=1
            u=2*C+1-u%2;hist.append(u)
        assert u==2 and n==[4]*4
        yield np.array(hist)
def direct():
    seq=np.stack(list(sequences()))
    n,k=seq.shape
    S=seq[:,1:]
    bits=np.zeros_like(seq)
    for j in range(4):
        for i in range(n):
            v=np.flatnonzero(seq[i,1:]==j)+1
            bits[i,v[:2]]=1
    codes=2*seq+bits
    codes[:,1:]+=8*(seq[:,:-1]//2)
    q,u=menu(codes)
    out=[]
    rng=np.random.default_rng(356)
    for t in range(k-2):
        # Compare every sampled prefix to all suffix completions and
        # enumerate each destination deck by its remaining bit counts.
        _,idx=np.unique(seq[:,:t+1],axis=0,return_index=True)
        for i in idx:
            hit=np.all(seq[:,:t+1]==seq[i,:t+1],axis=1)
            seen=seq[i,1:t+1];b=bits[i,1:t+1]
            p=np.zeros(16)
            for y,z in seq[hit,t+1:t+3]:
                assert y%2!=z%2
                def card(j):
                    return 2-np.bincount(b[seen==j],minlength=2)
                for l,h in product([0,1],repeat=2):
                    a=card(y);d=card(z)
                    v=4*(2*(y//2)+z//2)+2*l+h
                    p[v]+=a[l]*d[h]/(a.sum()*d.sum())/hit.sum()
            err=max(abs(p-q[i,t]))
            assert err<1.e-11
            if p.min()>0:
                value=rng.normal(size=16)
                sign=np.repeat([1.,-1.,-1.,1.],4)
                w=overlap(p[None,:])[0]
                truth=w*(value@sign)/4
                good=p@(w*value*sign/(4*q[i,t]))
                wrong=p@(4*w*value*sign)
                assert abs(truth-good)<1.e-10
                out.append((t,int(hit.sum()),err,abs(truth-good),abs(truth-wrong)))
            else:out.append((t,int(hit.sum()),err,np.nan,np.nan))
    return pd.DataFrame(out,columns=['time','completions','law_error','target_error','naive_error'])
if __name__=='__main__':
    t=direct();(ROOT/'results/S357').mkdir(exist_ok=True)
    t.to_csv(ROOT/'results/S357/enum.csv',index=False)
    print(t.agg(['size','count','max']).to_string())
