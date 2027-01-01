"""S743: all three assessments use one first-visit calibration only.
Also re-evaluate S739 with a trial loop and an independent sigmoid.
"""
import numpy as np,pandas as pd
from scipy.special import expit
from first_order import ROOT,BASE,tab
import return_three as f
import return_score as two
from return_forecast import HEADS,curve,GROUPS,LEE,save,digest
from return_risk import changes,permute_changes
from rest_compare import holm

OUT=BASE/'s743results'


def manual(g,tags,z,y,p,s):
    """Tabulated gain vs mean of trial scores, independently recalculated."""
    mapper,_=curve(g)
    assert (len(y),len(y[0]),len(HEADS),2)==p.shape
    u=np.mean(z>0,axis=-1)
    r=np.empty_like(p)
    for h,m in enumerate(mapper):
        d=m.slope*(2*u[:,:,h]-1)
        r[:,:,h,0]=expit(m.left+d)
        r[:,:,h,1]=expit(m.right-d)
    np.testing.assert_allclose(r,p,rtol=0,atol=1.e-14)
    e=np.empty_like(p)
    offset=0
    final=[]
    for a,row in enumerate(y):
        for j,truth in enumerate(row):
            pred=s[:,offset:offset+len(truth)]>0
            offset+=len(truth)
            if j==len(row)-1:final.append([])
            for side in range(2):
                fail=(pred[:,truth==side]!=side).astype(float)
                e[a,j,:,side]=fail.mean(1)
                if j==len(row)-1:final[-1].append(fail)
    assert offset==s.shape[1]
    errs=[]
    for t in range(len(y[0])-1):
        now=np.array([t,len(y[0])-1])
        v=changes(p[:,now],e[:,now])
        q=np.stack([p[:,t],p[:,-1],e[:,t],np.clip(e[:,t]+p[:,-1]-p[:,t],0,1)],axis=-1)
        for a,values in enumerate(final):
            for j,err in enumerate(values):
                direct=np.square(err[:,None,:]-q[a,:,j,:,None]).mean(-1)
                score=np.stack([v[k][a,:,j]for k in ['stored','fresh','known','updated']],axis=1)
                errs.append(abs(direct-score).max())
    assert max(errs)<1.e-13
    return e,dict(stage=tags,panel=g,people=len(y),trials=offset,probabilities=p.size,
                final_trials=sum(len(row[-1])for row in y),sigmoid_error=abs(p-r).max(),brier_error=max(errs))


def prior():
    two.verify()
    rows=[]
    for g in GROUPS:
        q,e=two.inputs(g)
        t,check=manual(g,'S739',q['quiet'],two.truth(g),q['risk'],q['task'])
        np.testing.assert_array_equal(t,e)
        r=changes(q['risk'],e)
        with np.load(two.OUT/(g+'.npz'))as z:
            for k in r:np.testing.assert_array_equal(z[k],r[k])
        rows.append(check)
    return rows


def combined():
    f.verify()
    with np.load(f.OUT)as a:p=a['probability'];q=a['quiet'];scores=a['task']
    y=[[f.target(k)for k in row[1:]]for row in f.names()]
    s=scores.transpose(2,0,1,3).reshape(2,-1)
    rates,check=manual(LEE,'S743',q,y,p,s)
    for i,row in enumerate(y):
        for j,t in enumerate(row):
            np.testing.assert_array_equal(rates[i,j],[two.rates(t,v>0)for v in scores[i,j]])
    return p,rates,check


def main():
    p,e,check=combined()
    checks=prior()+[check]
    n=len(e);assert n==53
    ix=np.random.default_rng(743).integers(n,size=(20000,n))
    def desc(v):return two.describe(v.mean((1,2)),ix)
    history=['previous_day','same_day']
    d=[];analysis=[];details=[];tests=[];store={}
    for j,name in enumerate(history):
        a=p[:,[j,2]];b=e[:,[j,2]]
        r=changes(a,b)
        dp=r['dp'];de=r['de'];d.append(r)
        lev,gap=two.components(dp-dp.mean(0),de-de.mean(0))
        np.testing.assert_allclose(lev+gap,r['individual'].mean(2),rtol=0,atol=1e-14)
        for h,sl in zip((*HEADS,'both'),(slice(1),slice(1,2),slice(2))):
            values={k:r[k][:,sl].mean()for k in ('stored','fresh','known','updated','repeat_gain','known_gain')}
            details.append(dict(history=name,head=h,persons=n,prior_task=b[:,0,sl].mean(),
                  final_task=b[:,1,sl].mean(),quiet_change=abs(dp[:,sl]).mean(),error_change=abs(de[:,sl]).mean(),
                  clipped=np.logical_or(b[:,0,sl]+dp[:,sl]>1,b[:,0,sl]+dp[:,sl]<0).mean(),
                  level=lev[:,sl].mean(),asymmetry=gap[:,sl].mean(),**values))
        mix=permute_changes(a,b,seed=743)
        boot=r['product'].mean((1,2))[ix].mean(1)-(dp[ix].mean(1)*de[ix].mean(1)).mean((1,2))
        lo,hi=np.quantile(boot,[.025,.975])
        np.testing.assert_allclose(lev.mean()+gap.mean(),mix['residual'],atol=1e-14,rtol=0)
        analysis.append(dict(history=name,n=n,common=r['common'].mean(),level=lev.mean(),asymmetry=gap.mean(),
                              lo=lo,hi=hi,**mix))
        for k in ('stored','fresh','known','updated','repeat_gain','known_gain'):
            store[name+'_'+k]=r[k]
    np.testing.assert_array_equal(d[0]['fresh'],d[1]['fresh'])
    for k in ('repeat_gain','known_gain'):
        tests.append(dict(contrast='previous_day',method=k,**desc(d[0][k])))
    for k in ('repeat_gain','known_gain'):
        tests.append(dict(contrast='previous_minus_same',method=k,**desc(d[0][k]-d[1][k])))
    np.testing.assert_allclose(d[0]['repeat_gain']-d[1]['repeat_gain'],
                                d[0]['stored']-d[1]['stored'],atol=1e-14,rtol=0)
    for rows,key in [(tests,'p_sign'),(analysis,'p_permutation')]:
        for r,v in zip(rows,holm([t[key]for t in rows])):r['holm']=v
    file=OUT/'trial.npz'
    save(file,probability=p,errors=e,**store)
    for k,rows in [('primary',tests),('diagnostic',details),('changes',analysis),
                   ('verified',checks),('readout',[digest([file])])]:tab(743,k,rows)
    print(pd.DataFrame(tests).round(7).to_string(index=False))
    print(pd.DataFrame(analysis).round(7).to_string(index=False))
    print(pd.DataFrame(details).query('head=="both"').round(5).to_string(index=False))
    print(pd.DataFrame(checks).to_string(index=False))


if __name__=='__main__':main()
