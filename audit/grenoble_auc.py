"""S694. Equal fold, equal random plan, equal participant, never pooled ROC."""
import sys
import numpy as np,pandas as pd
from scipy.stats import rankdata
from concurrent.futures import ProcessPoolExecutor
from grenoble import (NATIVE,SPLITS,FITTED,DRAWS,ARMS,SETS,record,path,save,
             sessions,main_cohort,BASE,ROOT,tab)
from grenoble_design import check
from grenoble_train import checked,KINDS
from impact_value import stats
from rest_compare import holm
from count_ledger import pairs,rate

AUDIT=BASE/'s694checks'
COMPARISONS=[(0,2),(0,1),(1,2)]


def compare(y,x):
    """Exact twice-Mann-Whitney-U and sorted count ledger, no rounding."""
    P=y.sum();M=len(y)-P
    assert min(P,M)>0 and x.shape[1]==len(y)
    ranks=rankdata(x,method='average',axis=1)
    double=2*ranks[:,y==1].sum(1)-P*(P+1)
    strata=np.zeros(len(y),int)
    v=np.stack([pairs(y,row,strata)for row in x])
    assert (v[:,0]==P*M).all()
    np.testing.assert_array_equal(double,2*v[:,1]+v[:,2])
    return double/(2*P*M),v[:,2]


def read(job):
    r=record(NATIVE,*job,skip=('x',))
    plan=record(SPLITS,*job)['fold']
    x=record(FITTED,*job)['scores']
    assert x.shape==(DRAWS,3,2,len(r['y']))and np.isfinite(x).all()
    for q in plan:check(r['y'],r['block'],q)
    return r,plan,x


def worker(job):
    g,i=job
    r,plan,x=read(job)
    y=r['y']
    levels=np.zeros((DRAWS,3,2,5))
    ties=np.zeros_like(levels,dtype=int)
    for j,q in enumerate(plan):
        for a,f in enumerate(q):
            for k in range(5):
                h=f==k
                levels[j,a,:,k],ties[j,a,:,k]=compare(y[h],x[j,a][:,h])
    assert ((levels>=0)&(levels<=1)).all()
    save(path(AUDIT,*job),fold_auc=levels,ties=ties)
    return levels.mean(-1),ties


def types(g):
    return (['primary','all']if g=='dry'else['primary'])


def subset(outputs,g,cohort):
    return [k for k in outputs if k[0]==g and (cohort=='all'or main_cohort(*k))]


def adjust(rows,field='holm'):
    for line,p in zip(rows,holm([r['p_sign']for r in rows])):line[field]=p


def summaries(out):
    family=[];modes=[];all_dry=[];spread=[];checks=[]
    for g in SETS:
        for cohort in types(g):
            keys=subset(out,g,cohort)
            s=np.array([out[key][0]for key in keys])
            v=np.array([out[key][1]for key in keys])
            checks.append(dict(dataset=g,scope=cohort,people=len(keys),fold_aucs=v.size,
                          tied_pairs=v.sum(),checked=v.size))
            for k,model in enumerate(KINDS):
                x=s[:,:,:,k]
                m=x.mean(1)
                for a,b in COMPARISONS:
                    y=m[:,a]-m[:,b]
                    z=x[:,:,a]-x[:,:,b]
                    np.testing.assert_allclose(y,z.mean(1),atol=1.e-15,rtol=0)
                    d=dict(dataset=g,model=model,arm=ARMS[a],reference=ARMS[b])
                    entry=dict(**d,level=m[:,a].mean(),baseline=m[:,b].mean(),**stats(y,694))
                    if cohort=='all':all_dry.append(entry)
                    elif (a,b)==(0,2):family.append(entry)
                    else:modes.append(entry)
                    w=z.mean(0)
                    spread.append(dict(**d,scope=cohort,n=len(keys),min_plan=w.min(),max_plan=w.max(),
                               positive_plans=(w>1.e-12).sum(),total_plans=len(w),
                               median_person=np.median(y),q25=np.quantile(y,.25),q75=np.quantile(y,.75)))
    assert len(family)==6 and len(modes)==12 and len(all_dry)==6
    assert sum(q['checked']for q in checks if q['scope']=='primary')==101*DRAWS*30
    adjust(family);adjust(modes);adjust(family+modes,'holm18')
    tab(694,'primary',family);tab(694,'decomposition',modes)
    tab(694,'sensitivity',all_dry);tab(694,'spread',spread);tab(694,'checks',checks)
    print(pd.DataFrame(family).to_string(index=False))


def main():
    checked()
    jobs=sessions()
    with ProcessPoolExecutor(4)as pool:
        out=dict(zip(jobs,pool.map(worker,jobs)))
    summaries(out)


if __name__=='__main__':main()
