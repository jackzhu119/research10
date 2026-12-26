"""S428. Build actual unordered EEG sets and competition sets without slot features.

Every interaction is symmetric in its neighbors. Only the study partition
(e.g., rows versus columns) routes evidence into separate competitions.
The output view removes the ordering. A separate evaluation table carries
the cue and the strata for choosing weights. No data from a future episode.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from first_order import BASE,tab
from appliance_eeg import center
from real_composition import partitions,episodes,OUT as PRIOR
from rotation_decomposition import save

HOME=BASE/'s428features'
OUT=BASE/'s428out'
DIMS=dict(erp=96,cross=36,noise=36)


def interactions(x):
    """Rowwise invariant neighbor summaries, directed by sample order inside each epoch."""
    h=len(x)
    a=[]
    def norm(z):
        q=(z-z.mean(1,keepdims=True)).reshape(h,-1)
        d=np.linalg.norm(q,axis=1,keepdims=True)
        return np.divide(q,d,out=np.zeros_like(q),where=d>0)
    # A[i,j,r] compares a suffix of i with the prefix of j.
    for r in range(1,9):
        a.append(norm(x[:,r:])@norm(x[:,:-r]).T)
    A=np.stack(a,axis=-1)
    def reduce(S):
        B=S[~np.eye(h,dtype=bool)].reshape(h,h-1,8)
        c=B.max(2)
        return np.column_stack([B.max(1),B.mean(1),c.max(1),c.mean(1)])
    return np.column_stack([reduce(A),reduce(A.transpose(1,0,2))])


def encode(x,z):
    """Waveforms only. z is iid and independent of every study recording."""
    h=len(x)
    F=center(x[:,4:]).reshape(h,-1)
    return np.column_stack([F,interactions(x),interactions(z)])


def checks():
    rng=np.random.default_rng(428)
    rows=[]
    for n in (4,6,12):
        for tag in ('overlap','ties','constant'):
            u=rng.normal(size=(n*3+16,8))
            x=u[3*np.arange(n)[:,None]+np.arange(16)]
            if tag=='ties':x[0]=x[1]
            if tag=='constant':x[:]=0
            z=rng.normal(size=x.shape)
            p=rng.permutation(n)
            r=encode(x,z)
            perm=np.max(abs(encode(x[p],z[p])-r[p]))
            inv=interactions(x[:,::-1])
            rev=np.max(abs(inv-np.roll(r[:,96:132],18,axis=1)))
            identical=np.max(abs(r[0,:132]-r[1,:132]))if tag!='overlap'else np.nan
            assert np.isfinite(r).all()and max(perm,rev)<1e-10
            if tag!='overlap':assert identical<1e-10
            rows.append(dict(n=n,case=tag,perm=perm,reversal=rev,identical=identical))
    tab(428,'checks',rows)


def build(g):
    HOME.mkdir(exist_ok=True)
    rng=np.random.default_rng([428,ord(g[0]),len(g)])
    all_rows=[];coverage=[];values=[]
    train_key=set();test_key=set()
    for i,(tag,person,session,test,M,X,ok,cue,status,pilot)in enumerate(episodes(g)):
        group=(tag,person,session)
        coverage.append(dict(tag=tag,test=test,person=person,session=session,command=i,
                        events=len(M),eligible=0,full=0,partitions=0))
        if status!='usable'or not 0<=cue<M.shape[1]:continue
        (test_key if test else train_key).add(group)
        shape=partitions(M)
        if shape is None:continue
        axes,code=shape
        if set(map(len,axes))!={6}:continue
        width=sum(map(len,axes));cov=coverage[-1];cov['eligible']=1
        for j in range(0,len(M)-width+1,width):
            r=slice(j,j+width)
            if len(np.unique(code[r]))!=width or not ok[r].all():continue
            p=rng.permutation(width)
            x=X[r][p]
            z=rng.normal(size=x.shape)
            F=encode(x,z)
            assert F.shape==(width,168) and np.isfinite(F).all()
            cov['full']+=1
            for h,ax in enumerate(axes):
                a=np.flatnonzero(np.isin(code[r][p],ax))
                # a is in random order. Only selection sampling and evaluation
                # below use indices in recorded time.
                values.append(F[a].astype(np.float32))
                mask=M[r][p[a]]
                assert len(mask)==6 and np.all(mask.sum(0)==1)
                y=int(np.flatnonzero(mask[:,cue])[0])
                recorded=np.argsort(p[a])
                slot=int(np.argsort(recorded)[y])
                all_rows.append(dict(tag=tag,person=person,session=session,command=i,rep=j//width,
                    axis=h,y=y,slot=slot,first=recorded[0],last=recorded[-1],pilot=pilot,test=int(test)))
                cov['partitions']+=1
    pd.DataFrame(coverage).to_csv(HOME/(g+'-coverage.csv'),index=False)
    if not values:
        print(g,'no supported partition',flush=True)
        return
    d=pd.DataFrame(all_rows)
    d['with_train']=[(a.tag,a.person,a.session)in train_key for a in d.itertuples()]
    truth=PRIOR/(g+'-scores.csv')
    if truth.exists()and truth.stat().st_size>1:
        keys=['tag','person','command','rep','axis','slot']
        old=pd.read_csv(truth)
        old=old[old.k==6][keys]
        now=d[(d.test==1)&d.with_train][keys]
        pd.testing.assert_frame_equal(old.sort_values(keys).reset_index(drop=True),
                                      now.sort_values(keys).reset_index(drop=True),check_dtype=False)
    d.to_csv(HOME/(g+'-records.csv'),index=False)
    np.save(HOME/(g+'-features.npy'),np.stack(values),allow_pickle=False)
    print(g,d.groupby(['tag','test']).size().to_dict(),flush=True)


if __name__=='__main__':
    for g in sys.argv[1:]:
        if g=='checks':checks()
        else:build(g)
