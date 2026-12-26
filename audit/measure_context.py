"""S309. What can be separated from a repeated schedule of conditions?

With unknown current a and previous b, mean at event e is a_{i(e)}+
b_{j(e)}. The design is the incidence matrix of a bipartite multigraph
after changing the sign on one set of vertices. Its nullspace consists
of the separate shifts on connected components. Thus the simple effect
a_i-a_k is identified exactly within components. A general contrast
is identified if it sums to zero on each component. The conclusions
extend feature by feature without a scalar noise model. This is the
usual estimability condition for two-way fixed effects. Lead and longer
history diagnostics use the design nullspace directly.
"""
from itertools import combinations,permutations
from pathlib import Path
from scipy.sparse import coo_matrix,csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.linalg import eigvalsh
import numpy as np
import pandas as pd
import sys
from measure_layout import mouse,BASE

MODELS={'plain':(0,),'past':(0,-1),'future':(0,1),'history':(0,-1,-2),
        'both':(0,-1,-2,1)}
def graph(label,k,trim=False):
    """k nonblank codes from zero and one optional blank at k."""
    v=k+1
    t=np.arange(2,len(label)-1)if trim else np.arange(1,len(label))
    i=label[t];j=label[t-1]
    e=coo_matrix((np.ones(len(i)),(i,j+v)),shape=(2*v,2*v)).tocsr()
    n,c=connected_components(e,directed=False)
    u,a=np.unique(c[:k],return_counts=True)
    h=np.bincount(i,minlength=v)
    nprev=e.getnnz(axis=1)[:k]
    p=e.data/e.sum(1).A1[e.nonzero()[0]]
    return dict(pairs=e.nnz,events=len(i),components=len(u),rank=k-len(u),
         max_component=a.max(),within_fraction=np.sum(a*(a-1))/(k*(k-1)),
         isolated=int(np.sum(h[:k]==0)),unique_predecessor=int(np.sum(nprev==1)),
         degree_mean=nprev.mean(),bits=-np.sum(e.data*np.log2(p))/len(i))
def aligned(label,k):
    correct=np.zeros(k,int);seen=np.zeros(k,int)
    before=np.full(k,-1,int)
    if label[0]!=k:seen[label[0]]=-len(label)
    for a,b in zip(label[1:],label[:-1]):
        if a==k:continue
        if seen[a]==0:before[a]=b
        elif seen[a]==1:correct[a]=(before[a]==b)
        seen[a]+=1
    return int((seen>=2).sum()),correct.sum()/max(1,(seen>=2).sum())
def design(a,k,terms):
    t=np.arange(2,len(a)-1)
    return np.hstack([np.eye(k+1)[a[t+j]]for j in terms])
def solve(D,y):
    """Full-rank portion of a small design. Numerical rank only."""
    U,s,V=np.linalg.svd(D,full_matrices=False)
    if len(V)!=D.shape[1]:raise ValueError('short block')
    r=int(np.sum(s>max(D.shape)*np.finfo(float).eps*s[0]))
    A=(V[:r].T/s[:r]**2)@V[:r]
    B=A@(csr_matrix(D.T)@y)
    return dict(A=A,null=V[r:],B=B,rank=r,rows=len(y),smax=s[0],smin=s[r-1])
def shared(fits,k):
    K=np.concatenate([np.ones((1,k))]+[x['null'][:,:k]for x in fits])
    _,s,V=np.linalg.svd(K,full_matrices=True)
    # Null vectors computed from design SVD have roundoff in the intercept.
    tol=100*max(K.shape)*np.finfo(float).eps*s[0]
    r=int(np.sum(s>tol))
    Q=V[r:].T
    assert np.max(np.abs(K@Q),initial=0)<1e-8
    return Q
def estimable(D,f):
    return np.linalg.norm(D@f['null'].T,axis=1)<=100*max(f['rows'],D.shape[1])*np.finfo(float).eps
def evaluate(A,B,den,k):
    g=A@B.T
    tr=g.trace()/k
    return tr/den,((tr**2-np.sum(g*g.T)/k**2)*.5)/den**2
def block(a,y,k):
    t=np.arange(2,len(a)-1)
    x=np.ascontiguousarray(y[2:-1],dtype=np.float64)
    views={m:design(a,k,v) for m,v in MODELS.items()}
    fit={m:solve(D,x)for m,D in views.items()}
    # Check exact graph rank against the direct projection on current effects.
    assert shared([fit['past']],k).shape[1]==graph(a,k,True)['rank']
    b=a[t]*(k+1)+a[t-1]
    return dict(code=b,nonblank=a[t]<k,y=x,views=views,fit=fit)
def energy(y):
    return np.einsum('ij,ij->',y,y)/len(y)-np.sum(np.mean(y,0)**2)
def effects(blocks,m,k):
    ff=[b['fit'][m]for b in blocks]
    Q=shared(ff,k)
    r=Q.shape[1]
    den=np.mean([energy(b['y'])for b in blocks])
    assert den>0
    amp=[];worst=[];curr=[];adj=[]
    for b,f in zip(blocks,ff):
        base=b['fit']['plain']
        if r:
            H=Q.T@f['A'][:k,:k]@Q
            L=Q.T@base['A'][:k,:k]@Q
            worst.append(eigvalsh(H,L)[-1])
            amp.append(H.trace()/L.trace())
        curr.append(Q.T@base['B'][:k])
        adj.append(Q.T@f['B'][:k])
    record=dict(model=m,estimable=r,common_share=r/(k-1),energy=den,
        inflation=np.mean(amp)if r else np.nan,worst=np.max(worst)if r else np.nan,
        minimum=min(shared([f],k).shape[1]for f in ff))
    for name,V in [('marginal',curr),('direct',adj),('change',[x-y for x,y in zip(curr,adj)])]:
        u=np.array([evaluate(V[i],V[j],den,k)for i,j in combinations(range(len(ff)),2)])
        record[name]=u[:,0].mean() if r else np.nan
        record[name+'_area']=u[:,1].mean() if r>=2 else np.nan
        record[name+'_min']=u[:,0].min()if r else np.nan
        record[name+'_max']=u[:,0].max()if r else np.nan
    return record
def scores(train,test):
    fit=train['fit'];X=test['views'];Y=test['y']
    seen=np.isin(test['code'],train['code'])
    valid=test['nonblank']
    plain=fit['plain']
    ok=estimable(X['plain'],plain)&valid
    sq={}
    for m,D in X.items():
        f=fit[m]
        res=csr_matrix(D)@f['B']
        res-=Y
        sq[m]=np.einsum('ij,ij->i',res,res)
        del res
    out=[]
    for m,D in X.items():
        can=estimable(D,fit[m])&ok
        for key,z in [('all',valid),('seen',valid&seen),('unseen',valid&~seen)]:
            which=can&z
            row=dict(model=m,subset=key,eligible=int(z.sum()),test=int(which.sum()))
            if which.any():
                tss=energy(Y[which])*which.sum()
                sse=sq[m][which].sum()
                control=sq['plain'][which].sum()
                row.update(tss=tss,sse=sse,control=control,gain=(control-sse)/tss if tss>0 else np.nan)
            out.append(row)
    return out
def run(g,j):
    if g not in ('images32','angles32','images2800'):raise ValueError(g)
    dst=BASE/f's309-{g}-{j:02}';dst.mkdir(exist_ok=True)
    order,y=mouse(g,j);a=order-1
    k=32 if g!='images2800'else 2800
    assert a.min()>=0 and a.max()<=k
    n,b=aligned(a,k)
    info=dict(group=g,number=j,conditions=k,comparable=n,same_previous=b,**graph(a,k))
    if k==2800:
        from context_bound import run as bound
        bound(g,j,order,y,BASE)
    if k==32:
        ix=np.array_split(np.arange(len(a)),3)
        q=[block(a[t],y[t],k)for t in ix]
        est=pd.DataFrame([dict(**effects(q,m,k))for m in MODELS])
        est.to_csv(dst/'effects.csv',index=False)
        rows=[]
        for i,h in permutations(range(3),2):
            rows.extend([dict(train=i,hold=h,**r)for r in scores(q[i],q[h])])
        pred=pd.DataFrame(rows)
        pred.to_csv(dst/'predict.csv',index=False)
        pd.DataFrame([dict(block=i,**graph(a[z],k,True))for i,z in enumerate(ix)]).to_csv(dst/'blocks.csv',index=False)
        print(est[['model','estimable','inflation','worst','marginal','direct','change']].round(5).to_string(index=False))
        print(pred[pred.subset=='all'].groupby('model')[['test','gain']].mean().round(5).to_string())
    print(g,j,'graph',info['rank'],'of',k-1,'same predecessor',b,'diversity',info['bits'],flush=True)
    pd.DataFrame([info]).to_csv(dst/'context.csv',index=False)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))

