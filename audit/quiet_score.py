"""S682-683. Assess exactly the recorded commands, including the first one.
The score calculation does not refit the probability model on its target.
"""
import numpy as np,pandas as pd
from scipy.special import xlogy
from sklearn.metrics import roc_auc_score
from quiet_transfer import check,combos,study,path,MODELS,labels,BASE,ROOT,tab
from quiet_risk import rates,brier
from impact_value import stats,finish
from count_ledger import pairs,rate

READ=BASE/'s682read'


def crosscheck(g,h,m,q,p,coeff):
    x=(2*int(q.sum())/len(q)-1)*np.array([1.,-1.])
    test=1/(1+np.exp(-np.array([coeff.left,coeff.right])-coeff.slope*x))
    common=1/(1+np.exp(-coeff.common_intercept-coeff.common_slope*x))
    np.testing.assert_allclose(p,[test,[coeff.side_left,coeff.side_right],.5*(x+1),[.5,.5],common],
                              atol=2.e-12,rtol=0)


def logloss(p,e):
    # A raw disagreement fraction may assign zero probability to an observed outcome.
    # Do not insert a smoothing parameter; record non-finite results.
    return -(xlogy(e,p)+xlogy(1-e,1-p))/np.log(2)


def record(g,h,m,k,coeff):
    with np.load(path(g,h,m,k))as z:
        assert z['models'].tolist()==MODELS
        q=z['quiet'];p=z['predictions'];task=z['task']
    crosscheck(g,h,m,q,p,coeff)
    y=labels(g,k);first=y[0]
    wrong=task!=y
    e=rates(y,task)
    start=wrong[0].astype(int)
    prob=p[:,first]
    flag=.5+.5*np.sign(p[2,first]-.5)
    # Exact same prompt. No waiting for a different requested side.
    r=dict(events=len(y),cue=first,first=start,error=e.mean(),flag=flag,
           left=e[0],right=e[1],bias=q.mean(),first_risk=prob[0])
    first_brier=brier(prob,start)
    full=brier(p,e).mean(1)
    check_full=np.mean([((p[:,j,None]-wrong[None,y==j])**2).mean(1)for j in [0,1]],0)
    np.testing.assert_allclose(full,check_full,rtol=0,atol=1.e-14)
    np.testing.assert_allclose(first_brier,(prob-start)**2,rtol=0,atol=1.e-14)
    for name,B,L,A in [('first',first_brier,logloss(prob,start),prob),('full',full,logloss(p,e).mean(1),p.mean(1))]:
        for j,a in enumerate(MODELS):
            r.update({f'{name}_{a}_brier':B[j],f'{name}_{a}_log':L[j],f'{name}_{a}_risk':A[j]})
    return r


def initial(t,d):
    # Compare participants only within the same first requested cue.
    y=t['first'].values
    x=t.first_risk.values
    f=t.cue.values
    cnt=pairs(y,x,f)
    manual=[];right=0.;width=0.;cases=0
    for _,v in t.groupby('cue'):
        width+=v.flag.sum()
        right+=v.flag.sum()*v['first'].mean()
        cases+=len(v)
        if v['first'].nunique()>1:
            manual.append((int(v['first'].sum())*int(len(v)-v['first'].sum()),
                           roc_auc_score(v['first'],v.first_risk)))
    assert cases==len(t)and sum(a for a,b in manual)==cnt[0]
    if cnt[0]:np.testing.assert_allclose(sum(a*b for a,b in manual)/cnt[0],rate(cnt),atol=1e-14,rtol=0)
    found=t.flag@t['first']
    return dict(**d,people=len(t),events=t.events.sum(),left_first=int((f==0).sum()),
                right_first=int((f==1).sum()),errors=int(y.sum()),first_wrong=y.mean(),
                balanced_accuracy=1-t.error.mean(),same_side_pairs=cnt[0],same_side_auc=rate(cnt),
                reviews=width,review_fraction=width/len(t),ties=int((t.flag==.5).sum()),detected=found,
                expected_random=right,extra_per_100_people=100*(found-right)/len(t),
                false_alarms=width-found,missed=y.sum()-found,
                review_yield=found/width if width else np.nan,random_yield=right/width if width else np.nan)


def packed(v,seed):
    z=stats(v,seed)
    return {a:b for a,b in z.items()if a not in ['better','worse','tied','p_sign']}


def main():
    check();READ.mkdir(exist_ok=True)
    for n in [682,683]:
        pri=[];levels=[];operating=[];cont=[];keys=[]
        coefficients=pd.read_csv(ROOT/f'results/S{n}/models.csv').set_index(['panel','head','route'])
        for g,h,m in combos():
            if (m=='raw')!=(n==682):continue
            coef=coefficients.loc[g,h,m]
            t=pd.DataFrame([record(g,h,m,k,coef)for k in study(g)])
            t.to_csv(READ/f'{g}-{h}-{m}.csv',index=False,float_format='%.17g')
            d=dict(panel=g,head=h,route=m)
            keys.append((g,h,m))
            operating.append(initial(t,d))
            for group in ['first','full']:
                b=t[f'{group}_curve_brier']
                ll=t[f'{group}_curve_log']
                meta=dict(**d,endpoint=group)
                for a in MODELS:
                    x=t[f'{group}_{a}_brier']
                    u=t[f'{group}_{a}_log']
                    good=bool(np.isfinite(u).all())
                    levels.append(dict(**meta,model=a,people=len(t),brier=x.mean(),log_bits=u.mean()if good else np.nan,
                                    impossible=int(np.isinf(u).sum()),risk=t[f'{group}_{a}_risk'].mean(),
                                    actual=t['first'].mean()if group=='first'else t.error.mean()))
                    if a=='curve':continue
                    cont.append(dict(**meta,baseline=a,**packed(x-b,n),log_bits_gain=(u-ll).mean()if good else np.nan))
                    if a=='side':
                        pri.append(dict(**meta,curve=b.mean(),side=x.mean(),**stats(x-b,n),
                                         log_bits_gain=(u-ll).mean()))
        assert len(pri)==(14 if n==682 else 22)
        finish(n,pri)
        tab(n,'workload',operating);tab(n,'controls',cont);tab(n,'levels',levels)
        q=pd.read_csv(ROOT/f'results/S{n}/primary.csv')
        print(q[['panel','head','route','endpoint','curve','side','mean','lo','hi','holm']].round(4).to_string(index=False))


if __name__=='__main__':main()
