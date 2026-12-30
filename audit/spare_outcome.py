"""S725-726. Same 36-option outcomes, fixed sensor loss for an entire run.
Dropout outcomes evaluated from S717 and S719, not the intact three-site head.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from spare_lock import (arm,tab,BASE,ROOT,file,verify,cases,locked,save,path,
     ASSESS,CHOICE,GIP,check,SCHEMES,digest,seal,JOBS)
from lead_dense import OUT as DENSE,dense
from lead_transfer import NATIVE
from lead_outcome import task,exact_choice
from impact_value import stats,finish

METRICS=('intact','worst','average','core','either_core','dense')


def points(credit,index,curr,policies,dense_value):
    rem=credit[index]
    values=np.stack([curr,rem.min(1),rem.mean(1),rem[:,2],rem[:,:2].mean(1),
                     np.full(len(curr),dense_value)],axis=1)
    # The minimum is taken over whole-recording outcomes, then average over choice ties.
    return policies@values


def one(job):
    n,s,d=job
    (N,k,R,x,y,_,b,t),_,edges=locked(d)
    with np.load(file(n,d))as q:
        np.testing.assert_array_equal(q['pairs'],edges)
        np.testing.assert_array_equal(q['methods'],arm.METHODS)
        np.testing.assert_array_equal(q['source'],np.array(s,dtype=str))
        w=q['probability'];idx=q['survivors'];tri=q['triples'];h=q['parameters']
    mask,answer,_=task(d,N,k,R,t)
    full=[]
    for sites,row in zip(tri,h):
        val=arm.predict(b[:,sites],(row[:-1],row[-1]))
        checkval=dense(x[:,sites],y,b[:,sites])
        np.testing.assert_allclose(val,checkval,atol=1.e-10)
        out,_,_=exact_choice(mask,val,answer,N,k)
        full.append(out[:,-1])
    full=np.stack(full)
    with np.load(path(d,ASSESS))as q:
        np.testing.assert_array_equal(q['pairs'],edges)
        records=q['correct'][:,:,-1];credit=records.mean(1)
    if n==726:
        with np.load(path(d,NATIVE))as q:
            np.testing.assert_array_equal(q['correct'][1,:,:,-1],records)
    with np.load(path(s,CHOICE))as q:base=q['policy'][0,SCHEMES.index('command')]@credit
    with np.load(path(d,DENSE))as q:ref=q['dense'][0].mean()
    value=points(credit,idx,full.mean(1),w,ref)
    np.testing.assert_allclose(value[:,3],base)
    assert (value[:,1]<=base+1.e-12).all()
    save(file(n,d,BASE/f's{n}credit'),full=full,values=value,metrics=METRICS,methods=arm.METHODS)
    return [dict(panel='GIPSA'if d[0]in GIP else d[0],subject=d[1],method=h,commands=len(answer),
                 extensions=len(tri),**dict(zip(METRICS,a)))for h,a in zip(arm.METHODS,value)]


def summarize(n,rows):
    effects=[];main=[];levels=[]
    for panel,a in rows.groupby('panel'):
        by=a.groupby(['subject','method'])[list(METRICS)].mean().reset_index()
        table={k:f.set_index('subject').sort_index()for k,f in by.groupby('method')}
        p=table['protected']
        for label,t in table.items():
            levels.append(dict(dataset=panel,method=label,n=len(t),commands=a[a.method==label].commands.sum(),
                 **t[list(METRICS)].mean().to_dict(),added=(t.intact-t.core).mean(),gap=(t.dense-t.intact).mean()))
            if label=='protected':continue
            for metric in ('worst','intact','average','either_core'):
                r=dict(dataset=panel,metric=metric,reference=label,
                       protected=p[metric].mean(),baseline=t[metric].mean(),**stats(p[metric]-t[metric],n))
                effects.append(r)
                if label=='intact'and metric in ('worst','intact'):main.append(r)
    assert len(main)==(14 if n==725 else 4)
    finish(n,main);tab(n,'levels',levels);tab(n,'contrasts',effects)
    tab(n,'outcome_seal',[seal(n,BASE/f's{n}credit')])
    # Parameter count for independent active and backup heads, including intercepts.
    tab(n,'storage',[dict(intact_coefficients=37,per_pair=13,backup_heads=3,coefficients=76,
           bytes_binary64=608,bytes_binary32=304,required_sites=3)])


def main():
    check(CHOICE);check(ASSESS)
    s=digest([path(j,DENSE)for j in JOBS])
    assert s==pd.read_csv(ROOT/'results/S723/seal.csv').to_dict('records')[0]
    assert digest([path(d,NATIVE)for n,s,d in cases()if n==726])==pd.read_csv(
        ROOT/'results/S719/cross_seal.csv').to_dict('records')[0]
    for n in (725,726):
        verify(n)
        with ProcessPoolExecutor(max_workers=3)as pool:
            items=list(pool.map(one,[c for c in cases()if c[0]==n]))
        t=pd.DataFrame([r for a in items for r in a])
        assert t.commands.sum()==len(arm.METHODS)*(6666 if n==725 else 2112)
        summarize(n,t)
        d=pd.read_csv(ROOT/f'results/S{n}/primary.csv')
        print(n,d[['dataset','metric','protected','baseline','mean','better','worse','holm']].round(5).to_string(index=False),flush=True)


if __name__=='__main__':main()
