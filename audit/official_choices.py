"""S687/688. Tagged example AUC vs offline command aggregation.
Only the command arm has a single fitted score scale per test character.
The pooled event arm is a diagnostic, not a usable command classifier.
"""
import numpy as np,pandas as pd
from moabb_source import ROOT,BASE,path,sessions,tab,FIT,PLAN,KINDS,ARMS,SETS
from moabb_native import record
from official_p300 import checked
from panel_native import masks
from count_ledger import pairs,rate
from impact_value import stats,finish

OUT=BASE/'s688choices'


def choices(x,codes,n):
    # Cross-check sums by physical coordinates, independent of the full mask table.
    s=x@masks(codes,n)
    z=np.bincount(codes,weights=x,minlength=n)
    v=z if n==36 else (z[:6,None]+z[None,6:]).ravel()
    np.testing.assert_allclose(v,s,rtol=0,atol=1e-9)
    t=s==s.max()
    np.testing.assert_array_equal(t,v==v.max())
    return t/t.sum()


def observer(y,code,arm,n):
    # Only roles in the other folds are arguments to the likelihood calculation.
    q=masks(code,n)
    views=[]
    for f in np.unique(arm):
        train=arm!=f
        cand=(q[train]==y[train,None]).all(0)
        if not cand.any():raise ValueError('Inconsistent physical design')
        views.append(cand/cand.sum())
    # Never intersect hypotheses across folds. Average the independently available credit.
    return np.asarray(views)


def report(g,i,s):
    r=record(g,i,s)
    with np.load(path(FIT,g,i,s))as z:p=dict(z)
    with np.load(path(PLAN,g,i,s))as z:arms=dict(z)
    target=r['target'];n=r['n'];m=n*r['R']
    a=[];b=[];c=[]
    labels=r['y'];codes=r['code']
    assert m*len(target)==len(labels)
    for arm in ARMS:
        f=arms[arm]
        for h in KINDS:
            score=p[arm+'_'+h]
            q=p[arm+'_'+h+'_auc']
            direct=np.array([rate(pairs(labels[f==j],score[f==j],np.zeros(sum(f==j),int)))for j in range(5)])
            np.testing.assert_array_equal(q,direct)
            a.append(dict(dataset=g,mode=n,person=i,session=s,model=h,arm=arm,auroc=q.mean()))
        for j,v in enumerate(target):
            t=slice(j*m,(j+1)*m)
            fold=f[t];code=codes[t]
            q=observer(labels[t],code,fold,n)
            np.testing.assert_allclose(q[:,v],1 if arm=='event'else 1/36,rtol=0,atol=0)
            c.append(dict(dataset=g,mode=n,person=i,session=s,arm=arm,item=j,
               fits=len(q),queries=m,accuracy=q[:,v].mean(),identified=int((q.max(1)==1).all())))
            for h in KINDS:
                z=choices(p[arm+'_'+h][t],code,n)
                b.append(dict(dataset=g,mode=n,person=i,session=s,model=h,arm=arm,item=j,
                  score=z[v],ties=int(z.max()!=1),choice=int(z.argmax())))
    return a,b,c


def main():
    checked()
    OUT.mkdir(exist_ok=True)
    a,b,c=zip(*(report(*v)for v in sessions()))
    def build(rows,name):
        d=pd.DataFrame([u for t in rows for u in t])
        d.to_csv(OUT/(name+'.csv'),index=False,float_format='%.17g')
        return d
    u=build(a,'auc');t=build(b,'commands');e=build(c,'observer')
    # Verify MAT labels and session coverage against both package and refit outputs.
    assert len(u)==192 and len(t)==4*560 and len(e)==2*560
    src=pd.read_csv(ROOT/'results/S687/verification.csv')
    for v in src.itertuples():
        ix=(u.dataset==v.dataset)&(u.arm==v.arm)&(u.model==v.model)
        assert ix.sum()==v.sessions and abs(u.auroc[ix].mean()-v.mean_refit)<1.e-12
    p=[];q=[];c=[];modes=[]
    for g in SETS:
        for h in KINDS:
            v=u[(u.dataset==g)&(u.model==h)]
            w=t[(t.dataset==g)&(t.model==h)]
            first=v.pivot(index=['person','session'],columns='arm',values='auroc')
            scores=w.pivot(index=['person','session','item'],columns='arm',values='score')
            predictions=w.pivot(index=['person','session','item'],columns='arm',values='choice')
            for r,f,stage in [(first,p,687),(scores,q,688)]:
                per=r.groupby('person').mean()
                assert len(per)==SETS[g]
                f.append(dict(dataset=g,model=h,units=len(r),event=per.event.mean(),command=per.command.mean(),
                              **stats(per.event-per.command,stage)))
            d=scores.event-scores.command
            assert w.ties.sum()==0
            c.append(dict(dataset=g,model=h,commands=len(d),ties=w.ties.sum(),
                 both=int(((scores.event==1)&(scores.command==1)).sum()),
                 only_event=int((d>0).sum()),only_command=int((d<0).sum()),
                 neither=int(((scores.event==0)&(scores.command==0)).sum()),
                 different=int((predictions.event!=predictions.command).sum())))
            for n,r in v.groupby('mode'):
                for arm,batch in r.groupby('arm'):
                    z=w[(w['mode']==n)&(w.arm==arm)]
                    modes.append(dict(dataset=g,model=h,mode=n,arm=arm,people=batch.person.nunique(),
                          sessions=len(batch),auc=batch.auroc.mean(),commands=len(z),correct=z.score.sum(),
                          accuracy=z.score.mean()))
    assert len(p)==len(q)==6
    finish(687,p);finish(688,q)
    tab(688,'pairs',c);tab(688,'layouts',modes)
    tab(688,'access',e.groupby(['dataset','mode','arm']).agg(
        people=('person','nunique'),commands=('item','size'),queries=('queries','sum'),
        views=('fits','sum'),identified=('identified','sum'),accuracy=('accuracy','mean')).reset_index())
    for s in [687,688]:print(pd.read_csv(ROOT/f'results/S{s}/primary.csv').round(5).to_string(index=False))


if __name__=='__main__':main()
