"""S745 unseal paired held inquiries. Never assume a target is always present."""
import numpy as np,pandas as pd
from scipy.stats import rankdata,binomtest
from sklearn.metrics import roc_auc_score
from gaze_forecast import BASE,ROOT,mv,IDS,seal,tab,name,TAGS,digest
from rest_compare import holm
from command_review import review

OUT=BASE/'s745score'
EPS=1e-12


def auc(y,x):
    if y.min()==y.max():return np.nan
    u=roc_auc_score(y,x)
    a=x[y,None];b=x[~y]
    v=((a>b)+.5*(a==b)).mean()
    np.testing.assert_allclose(u,v,atol=1.e-14)
    return v


def read(i):
    f=mv.name(mv.CB,i,1,'cal')
    y=mv.load('role',f)['y'][500:].reshape(50,10).astype(bool)
    good=y.any(1)
    assert y.sum()==good.sum()
    with np.load(name(i))as z:
        assert z['names'].tolist()==TAGS
        x=z['scores'];eye=z['eye'];prev=z['prior'];alt=z['alt']
        d,t,e,p,delay=z['timing']
        gap=int(z['gap'])
    checks=dict(i=i,commands=len(y),present=sum(good),absent=sum(~good),
        coverage=sum(eye),present_coverage=sum(eye&good),prior=sum(prev),registered=sum(alt),
        gap=gap,offset=d,train=t,check=e,percentile=p,duration_difference=delay)
    out=[]
    for k,s in zip(TAGS,x):
        w=review(s);u=(w*y).sum(1)
        ranks=rankdata(s[good],method='average',axis=1)
        v=(ranks[y[good]]-1)/9
        support=eye if k=='eye'else prev if k=='previous'else alt if k=='registered'else np.ones(len(y),bool)
        if k in ('eye','previous','registered'):assert np.all(w[~support]==.1)
        out.append(dict(i=i,arm=k,commands=len(y),present=sum(good),on_sensor=sum(support&good),
            correct=u.sum(),full_credit=u[good].mean(),within_auc=v.mean(),
            all_auc=auc(y.ravel(),s.ravel()),presence_auc=auc(good,s.max(1)),
            covered=u[good&support].mean()if (good&support).any()else np.nan))
    np.testing.assert_array_equal(x[4],x[3]+x[1])
    return checks,out


def main():
    mv.seal(mv.CB,True)
    assert seal()==pd.read_csv(ROOT/'results/S745/forecast.csv').to_dict('records')[0]
    vals=[read(i)for i in IDS]
    a=pd.DataFrame([q for q,b in vals]);b=pd.DataFrame([r for q,v in vals for r in v])
    OUT.mkdir(exist_ok=True)
    a.to_csv(OUT/'timing.csv',index=False);b.to_csv(OUT/'queries.csv',index=False)
    cols=list(a.loc[:,'commands':'registered'].columns)
    qc=dict(people=len(a),**a[cols].sum().to_dict(),shortest_gap_ticks=a.gap.min(),
          offset_min=a.offset.min(),offset_median=a.offset.median(),offset_max=a.offset.max(),
          median_train=a['train'].median(),median_held=a.check.median(),median_percentile=a.percentile.median(),
          held_positive=(a.check>0).sum(),min_dur_gap=a.duration_difference.min(),max_dur_gap=a.duration_difference.max())
    board=[]
    for k,v in b.groupby('arm'):
        board.append(dict(arm=k,n=len(v),**v.loc[:,'commands':'correct'].sum().to_dict(),
                         **v.loc[:,'full_credit':'covered'].mean().to_dict(),
                         evaluable_presence=v.presence_auc.notna().sum()))
    c=b.pivot(index='i',columns='arm',values='full_credit')
    tests=[]
    for u,v in [('eye','history'),('eye','previous'),('joint','eeg')]:
        d=c[u]-c[v]
        boot=np.random.default_rng(745).choice(d,(20000,len(d))).mean(1)
        w=int(sum(d>EPS));l=int(sum(d< -EPS))
        tests.append(dict(a=u,b=v,n=len(d),change=d.mean(),lo=np.quantile(boot,.025),
            hi=np.quantile(boot,.975),higher=w,lower=l,tied=len(d)-w-l,
            p=binomtest(w,w+l).pvalue if w+l else 1.))
    for z,j in zip(tests,holm([t['p']for t in tests])):z['holm']=j
    tab(745,'primary',tests);tab(745,'board',board);tab(745,'quality',[qc])
    tab(745,'readout',[digest(list(OUT.glob('*')))])
    print(pd.DataFrame([qc]).round(4).to_string(index=False))
    print(pd.DataFrame(board).round(5).to_string(index=False))
    print(pd.DataFrame(tests).round(7).to_string(index=False))


if __name__=='__main__':main()
