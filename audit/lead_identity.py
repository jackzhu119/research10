"""S718. Conditional reassignment of a derivation, never of trained weights.
Multiple visits or displays of one person are always moved together.
"""
import sys
import numpy as np,pandas as pd
from math import factorial
from itertools import permutations
from lead_choice import (BASE,ROOT,save,path,tab,digest,JOBS,PANELS,GIP,ROSTER,PLAN,
               VOTE,CHOICE,ASSESS,SCHEMES,TOL,check)
from rest_compare import holm

PANELS0=tuple(ROSTER)+('GIPSA',)
METHOD=('command','standardized')
OUT=BASE/'s718assignment'


def groups(g):
    if g=='GIPSA':return [[[(h,i,1)for i in range(2,22)]for h in GIP]]
    if g=='Guger':return [[[(g,i,1)for i in index]]for index in [[1,2],range(3,11)]]
    return [[[(g,i,v)for i in ROSTER[g]]for v in ([1,2]if g=='Lee'else [1])]]


def obtain(job):
    with np.load(path(job,CHOICE))as f:
        assert tuple(f['scheme'])==SCHEMES
        prefs=f['policy'][0]
    with np.load(path(job,ASSESS))as f:
        outcome=f['correct'][:,:,-1].mean(1);area=f['auc']
    return prefs,outcome,area


def design(g):
    sets=[]
    for stratum in groups(g):
        w=[];u=[];a=[]
        for jobs in stratum:
            t=[obtain(j)for j in jobs]
            w.append(np.stack([r[0]for r in t]));u.append(np.stack([r[1]for r in t]));a.append(np.stack([r[2]for r in t]))
        sets.append((np.stack(w),np.stack(u),np.stack(a)))
    return sets


def measure(dataset,method,sets,seed,savefile,regime='',ndraw=99999,nboot=20000):
    """sets: one (choice, credit, auc) tuple per stratum, shapes
    [matched visits, people, layouts]. Separate oracle for each context.
    """
    rand=np.random.default_rng(seed);bt=np.random.default_rng([seed,1])
    n=sum(v[0].shape[1]for v in sets)
    sim=np.zeros(ndraw);boot=np.zeros((nboot,3));storage={}
    p0=dict.fromkeys(('own','shuffle','different','oracle','mode','auc','random_auc','modal_auc'),0.)
    for j,(w,u,area)in enumerate(sets):
        D,N,P=w.shape
        assert w.shape==u.shape==area.shape and N>1
        np.testing.assert_allclose(w.sum(-1),1.,atol=1.e-14,rtol=0)
        # Recipient by donor. Only the pair choice moves.
        a=(u@w.transpose(0,2,1)).mean(0)
        s=(area@w.transpose(0,2,1)).mean(0)
        own=np.diag(a)
        np.testing.assert_allclose(own,(w*u).sum(-1).mean(0))
        different=(a.sum(1)-own)/(N-1)
        high=u.mean(1).max(1).mean()
        other=w.sum(axis=1,keepdims=True)-w
        top=other>=other.max(axis=2,keepdims=True)-TOL
        votes=top/top.sum(2,keepdims=True)
        mode=np.sum(votes*u,axis=2).mean()
        modal_auc=np.sum(votes*area,axis=2).mean()
        terms=[own.mean(),a.mean(),different.mean(),high,mode,np.trace(s)/N,s.mean(),modal_auc]
        for k,v in zip(p0,terms):p0[k]+=float(v*N/n)
        ii=np.arange(N)
        for start in range(0,ndraw,5000):
            view=sim[start:start+5000]
            perm=rand.permuted(np.broadcast_to(ii,(len(view),N)),axis=1)
            # independently permute each row of donors
            assert (np.sort(perm,axis=1)==ii).all()
            view+=a[ii,perm].sum(1)/n
        # Analytical expectation, also checked by exhaustive assignments
        # for small panels. The exact finite null variance has a closed form.
        if N<=8:
            vals=np.fromiter((a[ii,list(v)].mean()for v in permutations(range(N))),float,factorial(N))
            np.testing.assert_allclose(vals.mean(),a.mean(),atol=1.e-13,rtol=0)
            residual=a-a.mean(0)[None,:]-a.mean(1)[:,None]+a.mean()
            np.testing.assert_allclose(vals.var(),np.sum(residual**2)/(N*N*(N-1)),atol=1e-13,rtol=0)
        count=bt.multinomial(N,np.full(N,1./N),nboot)/N
        boot[:,0]+=N/n*(count@own)
        boot[:,1]+=N/n*np.einsum('ij,ij->i',count@a,count)
        boot[:,2]+=N/n*np.mean([(count@x).max(1)for x in u],0)
        storage.update({f'credit{j}':a,f'choice{j}':w,f'utility{j}':u,f'auc{j}':s})
    gain=p0['own']-p0['shuffle']
    B=boot[:,0]-boot[:,1];O=boot[:,0]-boot[:,2]
    lo,hi=np.quantile(B,[.025,.975]);l,h=np.quantile(O,[.025,.975])
    draws=int((sim>=p0['own']-TOL).sum())
    # Recipient-donor arrays are private; only summary measures are public.
    save(savefile,**storage,resampled=boot,permuted=sim)
    return dict(dataset=dataset,method=method,regime=regime,people=n,**p0,
                advantage=gain,lo=lo,hi=hi,vs_oracle=p0['own']-p0['oracle'],oracle_lo=l,oracle_hi=h,
                permuted=ndraw,exceed=draws,p_perm=(draws+1)/(ndraw+1),sim_mean=sim.mean(),
                sim_sd=sim.std(ddof=1))


def adjust(rows):
    for r,p in zip(rows,holm([q['p_perm']for q in rows])):r['holm']=p


def main():
    check(CHOICE);check(ASSESS)
    rows=[]
    for g in PANELS0:
        sets=design(g)
        for method in METHOD:
            ws=[(w[:, :, SCHEMES.index(method)],u,s)for w,u,s in sets]
            row=measure(g,method,ws,718,OUT/f'{g}-{method}.npz',regime='within')
            rows.append(row)
    assert len(rows)==14
    adjust(rows)
    tab(718,'pairing',rows);tab(718,'seal',[digest(list(OUT.glob('*.npz')))])
    print(pd.DataFrame(rows).query('method=="command"')[['dataset','own','shuffle','advantage','oracle','vs_oracle','holm']].to_string(index=False))


if __name__=='__main__':main()
