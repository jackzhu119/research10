"""Independent exhaustive assignments using literal, per-split prediction."""
from itertools import product
import numpy as np
from pair_audit import assess


def oracle(blocks,folds,penalty):
    n=sum(len(k[0]) for k in blocks)
    y=np.concatenate([a[0] for a in blocks])
    x=np.concatenate([a[1] for a in blocks])
    g=np.zeros((n,n),int)
    grp=np.concatenate([np.full(len(a[0]),i) for i,a in enumerate(blocks)])
    for i,b in enumerate(blocks):
        g[np.ix_(grp==i,grp==i)]=b[2]
    part=np.array(list(product(range(folds),repeat=n)))
    empty=np.zeros_like(part,bool)
    for i in range(n):
        empty[:,i]=~(((part!=part[:,i,None])&y)@g[i]>0)
    z=np.zeros((3,5))
    for i,j in product(np.flatnonzero(y),np.flatnonzero(~y)):
        co=part[:,i]==part[:,j]
        a,b=empty[co,i],empty[co,j]
        direct=(a>b)+.5*(a==b)
        base=(x[i]>x[j])+.5*(x[i]==x[j])
        if np.isinf(penalty):after=np.where(a==b,base,a.astype(float))
        else:
            first=x[i]-penalty*(~a)
            second=x[j]-penalty*(~b)
            after=(first>second)+.5*(first==second)
        entry=[1.,base,direct.mean(),np.maximum(0,after-base).mean(),np.maximum(0,base-after).mean()]
        z[0 if grp[i]==grp[j] else 1]+=entry
        z[2]+=entry
    return z,len(part)


def audit():
    rng=np.random.default_rng(568)
    out=[]
    for j in range(80):
        folds=2+j%2
        blocks=[]
        for size in [[3,3],[4,3],[6],[2,2,2],[4,2,2]][j%5]:
            t=rng.random(size)<.4
            s=rng.integers(-2,3,size=size).astype(float)
            v=np.triu(rng.random((size,size))<rng.uniform(.1,.9),1)
            blocks.append((t,s,v|v.T))
        special=[]
        for t,s,g in blocks:
            k=rng.permutation(len(t))
            special.append((t[k],s[k],g[k][:,k]))
        for pen in [0.,1.,np.inf]:
            z,n=oracle(blocks,folds,pen)
            a=assess(blocks,folds,pen);b=assess(special[::-1],folds,pen)
            errors=[]
            for i,tag in enumerate(['within','between','all']):
                r=z[i];m=r[0]
                if not m:
                    assert a[tag] is None and b[tag] is None
                    continue
                for ans in (a[tag],b[tag]):
                    assert m==ans['pairs']
                    ref=(r[1:]/m).tolist()+[(r[1]+r[3]-r[4])/m]
                    errors.append(max(abs(ans[k]-x)for k,x in zip(['base','contact','gain','harm','joint'],ref)))
            if max(errors or [0])>1.e-11:raise AssertionError((a,z))
            out.append((folds,'lex'if np.isinf(pen)else str(int(pen)),n,max(errors or [0.])))
    return out


if __name__=='__main__':
    import pandas as pd
    from first_order import tab
    a=pd.DataFrame(audit(),columns=['folds','penalty','allocations','error'])
    d=a.groupby(['folds','penalty']).agg(scenarios=('error','size'),assignments=('allocations','sum'),worst=('error','max')).reset_index()
    tab(568,'exhaustive',d)
    print(d.to_string(index=False))
