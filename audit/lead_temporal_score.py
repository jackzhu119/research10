"""S721. Read the previously locked directions and score independent commands.
Only the single half-split is used for participant-level significance tests.
"""
from functools import lru_cache
import numpy as np,pandas as pd
from lead_temporal import (METHODS,cohorts,verify,filename,BASE,inventory,save,tab,path,ROOT)
from lead_transfer import NATIVE,locked
from lead_outcome import exact_choice,task
from impact_value import stats,finish

OUT=BASE/'s721performance'


@lru_cache(None)
def future(d):
    (n,k,r,_,_,_,x,t),_,pairs=locked(d)
    code,answer,alias=task(d,n,k,r,t)
    assert not alias and (code.sum(1)==r*k).all()
    with np.load(path(d,NATIVE))as f:
        np.testing.assert_array_equal(f['pairs'],pairs)
        assert list(f['modes'])==['reuse','refit']
        old=f['correct']
    return n,k,x,pairs,code,answer,old


def evaluate(j):
    g,mode,s,d,donors=j
    with np.load(filename(mode,d))as f:
        p=f['policy'];z=f['directions'];ps=f['pairs']
        assert list(f['methods'])==METHODS
        np.testing.assert_array_equal(f['donors'],[a[1]for a,b in donors])
    n,k,x,pairs,a,y,old=future(d)
    np.testing.assert_array_equal(ps,pairs)
    rows=[];out=[];cosines=[];maxdiff=0
    for i,name in enumerate(METHODS):
        credit=np.zeros(len(y));cosine=0
        for j in np.flatnonzero(p[i]>0):
            left,right=pairs[j]
            h=x[:,left]-x[:,right]
            score=h@z[i,j]
            c,delta,ties=exact_choice(a,score,y,n,k)
            if name in ['reuse','refit','fresh']:
                # S719 uses an intercept and the unnormalized direction.
                maxdiff+=int(np.sum(c[:,-1]!=old[0 if name=='reuse'else 1,j,:,-1]))
            credit+=p[i,j]*c[:,-1]
            cosine+=p[i,j]*(z[i,j]@z[METHODS.index('refit'),j])
        out.append(credit);cosines.append(cosine)
        rows.append(dict(dataset=g,split=mode,direction='day2'if g=='Lee'else d[0],
             person=s[1],commands=len(y),donors=len(donors),method=name,credit=credit.mean(),cosine=cosine))
    assert maxdiff==0
    save(filename(mode,d,OUT),credit=out,methods=METHODS,cosine=cosines)
    return rows


def main():
    verify()
    for r in pd.read_csv(ROOT/'results/S719/cross_seal.csv').itertuples():
        from lead_choice import digest
        items=[path(d,NATIVE)for g,m,s,d,a in cohorts()if m=='loo']
        meta=digest(items)
        assert meta=={k:getattr(r,k)for k in meta}
    t=pd.DataFrame([r for j in cohorts()for r in evaluate(j)])
    tab(721,'outcome_seal',inventory(OUT))
    report=[];directions=[];tests=[];means=[]
    for (g,mode),rows in t.groupby(['dataset','split']):
        a=rows.groupby(['person','method'])[['credit','cosine']].mean().reset_index()
        z=a.pivot(index='person',columns='method',values='credit')
        for name in METHODS:
            for d,ch in rows[rows.method==name].groupby('direction'):
                directions.append(dict(panel=g,split=mode,destination=d,method=name,people=len(ch),
                        donors=int(ch.donors.iloc[0]),commands=ch.commands.sum(),mean=ch.credit.mean(),cosine=ch.cosine.mean()))
            meta=dict(panel=g,split=mode,method=name,people=len(z))
            means.append(dict(**meta,mean=z[name].mean(),cosine=a[a.method==name].cosine.mean()))
            if name=='mapped':continue
            diff=(z['mapped']-z[name]).to_numpy()
            if mode=='split':
                b=dict(panel=g,reference=name,candidate=z.mapped.mean(),baseline=z[name].mean(),**stats(diff,721))
                report.append(b)
                if name in ('reuse','donor_destination'):tests.append(b)
    finish(721,tests)
    tab(721,'contrasts',report);tab(721,'performance',means);tab(721,'directions',directions)
    print(pd.DataFrame(means).pivot(index='method',columns=['panel','split'],values='mean').round(4))
    print('All S719 selected reuse and refit 36-option decisions agree.')


if __name__=='__main__':main()
