"""S723. What is lost with a single derivation? Same commands, temporal
features, and OAS LDA. Retrospective maxima are not deployable policies.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from scipy.linalg import helmert
from lead_choice import (PLAN,VOTE,CHOICE,ASSESS,JOBS,GIP,SCHEMES,check,locked,path,tab,
                        BASE,ROOT,digest,head,moments,margin,save)
from lead_outcome import task,exact_choice
from lead_transfer import NATIVE
from impact_value import stats,finish

OUT=BASE/'s723dense'


def dense(a,y,b,contrast=False):
    def form(x):
        x=x-x.mean(2,keepdims=True)
        if contrast:z=helmert(x.shape[1])@x
        else:z=x-x.mean(1,keepdims=True)
        return z.reshape(len(z),-1)
    return margin(head(moments(form(a),y)),form(b))


def one(job):
    (n,k,R,x,y,_,b,t),_,ps=locked(job)
    g,i,v=job
    panel='GIPSA'if g in GIP else g
    masks,truth,_=task(job,n,k,R,t)
    dense_credit=[]
    for basis in (False,True):
        s=dense(x,y,b,basis)
        c,delta,_=exact_choice(masks,s,truth,n,k)
        dense_credit.append(c[:,-1])
    with np.load(path(job,CHOICE))as q:
        assert list(q['scheme'])==list(SCHEMES)
        w=q['policy'][0]
    with np.load(path(job,ASSESS))as q:
        np.testing.assert_array_equal(q['pairs'],ps)
        result=q['correct'][:,:,-1]
    selected=w[SCHEMES.index('command')]
    average=w[SCHEMES.index('donor_mean')]
    best=result.mean(1).max()
    meta=dict(panel=panel,subject=i,direction=(g if g in GIP else str(v)),sites=x.shape[1],
              commands=len(truth),dense=np.mean(dense_credit[0]),helmert=np.mean(dense_credit[1]),
              selected=(selected@result).mean(),donor=(average@result).mean(),uniform=result.mean(),best=best)
    assert best>=meta['selected']-1.e-12
    if g in GIP or (g=='Lee' and v==2):
        with np.load(path(job,NATIVE))as c:
            pref=c['policy'][SCHEMES.index('command')]
            outputs=c['correct'][:,:,:,-1]
        np.testing.assert_array_equal(outputs[1],result)
        meta.update(prescribed=(pref@result).mean(),reuse=(pref@outputs[0]).mean())
    save(path(job,OUT),dense=dense_credit,selected=selected@result,common=average@result,mean=result.mean(1))
    return meta


def summarize(d):
    results=[];decomp=[];paired=[]
    keys=['sites','dense','helmert','selected','donor','uniform','best']
    for g,t in d.groupby('panel'):
        a=t.groupby('subject')[keys].mean()
        high=0.
        for _,z in t.groupby('direction'):
            h=[]
            for j in z.itertuples():
                key=(j.direction if g=='GIPSA'else g,j.subject,1 if g=='GIPSA'else int(j.direction))
                with np.load(path(key,OUT))as f:h.append(f['mean'])
            high+=len(z)*np.mean(h,axis=0).max()/len(t)
        assert a.best.mean()>=high-1e-12
        diff=a.dense-a.selected
        results.append(dict(dataset=g,commands=t.commands.sum(),available=int(a.sites.max()),
                    dense=a.dense.mean(),selected=a.selected.mean(),**stats(diff,723)))
        decomp.append(dict(dataset=g,n=len(a),**a.mean().to_dict(),best_common=high,
                    gap=diff.mean(),vs_personal_max=(a.dense-a.best).mean(),
                    vs_chosen=(a.best-a.selected).mean(),vs_donor=(a.selected-a.donor).mean()))
        target=t[t.reuse.notna()]
        if len(target):
            v=target.groupby('subject')[['reuse','prescribed','selected','dense','helmert']].mean()
            paired.append(dict(dataset=g,commands=target.commands.sum(),**v.mean().to_dict(),
                  **stats(v.dense-v.prescribed,723)))
    tab(723,'decomposition',decomp);tab(723,'return',paired);finish(723,results)


def main():
    for f in (PLAN,VOTE,CHOICE,ASSESS):check(f)
    s=digest([path(j,NATIVE)for j in JOBS if j[0]in GIP or j[2]==2])
    assert s==pd.read_csv(ROOT/'results/S719/cross_seal.csv').to_dict('records')[0]
    with ProcessPoolExecutor(max_workers=4)as pool:t=pd.DataFrame(pool.map(one,JOBS))
    assert len(t)==256 and t.commands.sum()==6666 and len(t.groupby(['panel','subject']))==184
    summarize(t)
    tab(723,'seal',[digest([path(j,OUT)for j in JOBS])])
    print(t.groupby('panel')[['dense','helmert','selected','donor','uniform','best']].mean().round(4))


if __name__=='__main__':main()
