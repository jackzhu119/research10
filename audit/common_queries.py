"""S691. AUROC algebra with paired requests and exact class/run matching.
Scores from a given training set are compared only against each other.
"""
from concurrent.futures import ProcessPoolExecutor
import math
from collections import defaultdict
import numpy as np,pandas as pd
from matched_design import load,record,REPS,ROOT,BASE,path,sessions,KINDS,SETS
from matched_train import SCORE,verify,tab,save
from matched_utility import READ
from impact_value import stats,finish
from count_ledger import rate,pairs

OUT=BASE/'s691audit'
NAMES=['event','command','event_within','command_within','matched','total','context','refit','weighting']


def matrix(x,q):
    # Shapes (two heads, one or more complete requests, slots) and (requests, slots).
    d,c,m=x.shape
    assert q.shape==(c,m)and np.ptp(q.sum(1))==0
    a=x[:,q==1].reshape(d,c,-1,1)
    b=x[:,q==0].reshape(d,c,1,-1)
    return 2*(a>b).astype(np.int8)+(a==b)


def components(FE,FG,WE,WG,M):
    # W and M are fold-averaged scores for the same subject and session.
    return np.array([FE,FG,WE,WG,M,FE-FG,(FE-WE)-(FG-WG),WE-M,M-WG])


def session(key):
    g,i,s=key
    r=record(*key);z=load(*key)
    with np.load(path(SCORE,*key))as a:
        mixed=a['events'];cached=a['packed'];offset=a['offset']
    with np.load(path(READ,*key))as a:previous=a['per_draw'][:,:,:,0]
    y=r['y'];C=len(r['target']);L=len(y)//C;command=np.arange(len(y))//L
    roles=y.reshape(C,L)
    bank=z['banks']
    rn=np.unique(r['run'],return_inverse=True)[1]
    assert not np.ptp(rn.reshape(C,L),axis=1).any()
    counts=np.eye(rn.max()+1,dtype=int)[rn[::L]]
    idx={tuple(np.flatnonzero(b)):j for j,b in enumerate(bank)}
    W=[];F=[];sizes=[]
    # A key is (number of test commands in each run, held command).
    eligible=defaultdict(list);votes={};group=[]
    for j,b in enumerate(bank):
        units=np.flatnonzero(b)
        x=cached[:,offset[j]:offset[j+1]]
        comp=matrix(x.reshape(2,len(units),L),roles[b])
        test=b[command]
        f=[];v=[]
        for k,u in enumerate(x):
            f.append(rate(pairs(y[test],u,np.zeros(len(u),int))))
            p=pairs(y[test],u,command[test])
            assert p[0]==comp[k].size and 2*p[1]+p[2]==comp[k].sum()
            v.append(rate(p))
        F.append(f);W.append(v)
        size=tuple(counts[b].sum(0))
        sizes.append(size)
        group.append(comp)
        for pos,t in enumerate(units):
            code=(size,int(t))
            eligible[code].append((j,pos))
            votes[code]=votes.get(code,0)+comp[:,pos].astype(np.int32)
    W=np.array(W);F=np.array(F)
    for (size,t),v in eligible.items():
        # Check the number of admissible fits with a separate closed form.
        if C==35:
            assert len(v)==REPS
        else:
            available=counts.sum(0)-counts[t]
            need=np.asarray(size)-counts[t]
            assert len(v)==math.prod(math.comb(int(a),int(b))for a,b in zip(available,need))
    records=[];all_n=0;all_m=0;alt=0.;lengths=[]
    for rep,(x,h,b)in enumerate(zip(mixed,z['event'],z['block'])):
        u=matrix(x.reshape(2,C,L),roles)
        row=h.reshape(C,L)
        pos=row[roles==1].reshape(C,-1,1)
        neg=row[roles==0].reshape(C,1,-1)
        out=[]
        for j in range(5):
            mask=h==j
            ix=idx[tuple(np.flatnonzero(b==j))]
            size=sizes[ix]
            selected=(pos==j)&(neg==j)
            n=int(selected.sum())
            assert n>0
            p=int(y[mask].sum());q=int(mask.sum()-p)
            np.testing.assert_array_equal(np.bincount(rn[mask],minlength=len(size)),L*np.array(size))
            assert p==sum(size)*int(roles[0].sum())
            all_n+=n;all_m+=p*q
            combined=np.zeros(2)
            direct=np.zeros(2)
            for t in np.flatnonzero(selected.any((1,2))):
                key2=(size,int(t))
                v=eligible[key2]
                lengths.append(len(v))
                within=selected[t]
                combined+=votes[key2][:,within].sum(1)/len(v)
                if rep==0:
                    # Independently count directly in each compatible withheld fit.
                    direct+=np.mean([group[k][:,a][:,within].sum(1)for k,a in v],axis=0)
            if rep==0:
                alt=max(alt,float(max(abs(direct-combined))))
                np.testing.assert_allclose(direct,combined,atol=1e-8,rtol=0)
            M=combined/(2*n)
            FG=F[ix];WG=W[ix]
            FE=[];WE=[]
            for k,a in enumerate(x):
                FE.append(rate(pairs(y[mask],a[mask],np.zeros(mask.sum(),int))))
                d=pairs(y[mask],a[mask],command[mask])
                assert d[0]==n and 2*d[1]+d[2]==u[k][selected].sum()
                WE.append(rate(d))
            out.append(components(np.array(FE),FG,np.array(WE),WG,M))
        records.append(np.mean(out,0))
    a=np.array(records)
    assert a.shape==(REPS,len(NAMES),2)
    np.testing.assert_allclose(a[:,:2],previous,atol=1e-13,rtol=0)
    np.testing.assert_allclose(a[:,5],a[:,6:].sum(1),atol=1e-13,rtol=0)
    save(path(OUT,*key),names=NAMES,values=a,within=all_n,total=all_m)
    return a,dict(dataset=g,sessions=1,eligible=all_n,all_pairs=all_m,minimum=min(lengths),maximum=max(lengths),gap=alt)


def main():
    verify()
    jobs=list(sessions())
    with ProcessPoolExecutor(3)as pool:computed=list(pool.map(session,jobs))
    d=dict(zip(jobs,[q[0]for q in computed]))
    t=pd.DataFrame([q[1]for q in computed])
    tab(691,'support',t.groupby('dataset').agg(dict(sessions='sum',eligible='sum',all_pairs='sum',
         minimum='min',maximum='max',gap='max')).reset_index())
    a=[];p=[]
    for g,n in SETS.items():
        person=np.stack([np.mean([d[k]for k in jobs if k[:2]==(g,i)],axis=(0,1))for i in range(1,n+1)])
        assert person.shape==(n,len(NAMES),2)
        for j,h in enumerate(KINDS):
            t=pd.DataFrame(person[:,:,j],columns=NAMES)
            a.append(dict(dataset=g,model=h,n=n,**t.mean().to_dict()))
            p.append(dict(dataset=g,model=h,event=t.event_within.mean(),reference=t.matched.mean(),
                         **stats(t.refit,691)))
    tab(691,'components',a)
    finish(691,p)
    print(pd.DataFrame(a).round(6).to_string(index=False))
    print(pd.read_csv(ROOT/'results/S691/primary.csv').round(6).to_string(index=False))


if __name__=='__main__':main()
