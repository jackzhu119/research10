"""S751. Test calibrated predictions with absences and pre-onset choices."""
from eye_choices import (np,pd,mv,seal,path,ALPHABET,BASE,ROOT,tab,IDS,MODELS,EARLY,digest)
from command_review import review
from rest_compare import holm
from scipy.stats import binomtest

READ=BASE/'s751results'
EPS=1.e-12


def one(i):
    with np.load(path(i))as z:
        assert z['models'].tolist()==MODELS and z['early'].tolist()==EARLY
        b=int(z['arm']);logp=z['forecast'];d=z['pre'];c=z['code']
        seen=z['seen'];valid=z['valid']
    f=mv.name(mv.CB,i,1,'cal')
    y=mv.load('role',f)['y'][500:].astype(int).reshape(50,10)
    np.testing.assert_array_equal(mv.load('display',f)['code'][500:].reshape(50,10),c)
    g=y.sum(1)>0;t=np.column_stack([y,~g])
    u=(y*c).sum(1)[g]
    assert len(u)==g.sum()and len(ALPHABET)==28
    assert i in IDS[1-b::2]and np.all(t.sum(1)==1)
    early=[];obs=[]
    for n,s in zip(EARLY,d):
        score=review(s[g])[np.arange(g.sum()),u]
        ten=(review(np.take_along_axis(s,c,axis=1))*y).sum(1)[g]
        assert (score<=ten+EPS).all()
        early.append(dict(i=i,arm=b,method=n,queries=len(t),present=g.sum(),credit28=score.mean(),
                          credit10=ten.mean(),hits28=score.sum(),hits10=ten.sum(),
                          before_support=seen.sum(),aligned_support=valid.sum()))
    for n,lp in zip(MODELS,logp):
        p=np.exp(lp);guess=review(lp)
        loss=-(t*lp).sum(1)
        np.testing.assert_allclose(loss,-np.log(p.flatten()[t.ravel()==1]),atol=1e-12,rtol=1e-12)
        a=(guess*t).sum(1)
        q=(review(lp[:,:10])*y).sum(1)
        assert np.all(q[g]+EPS>=a[g])
        obs.append(dict(i=i,arm=b,model=n,queries=len(t),present=g.sum(),absent=(~g).sum(),
          hits=a.sum(),absent_hits=a[~g].sum(),absent_false=(1-a[~g]).sum(),
          present_hits=a[g].sum(),false_rejections=guess[g,-1].sum(),all_credit=a.mean(),
          absent_credit=a[~g].mean(),present_credit=a[g].mean(),forced10=q[g].mean(),
          nll=loss.mean(),brier=((p-t)**2).sum(1).mean()))
    return early,obs


def describe(name,d):
    w=int(sum(d>EPS));l=int(sum(d< -EPS))
    x=np.random.default_rng(751).choice(d,(20000,len(d))).mean(1)
    return dict(contrast=name,n=len(d),mean=d.mean(),lo=np.quantile(x,.025),hi=np.quantile(x,.975),
        higher=w,lower=l,tied=len(d)-w-l,p=binomtest(w,w+l).pvalue if w+l else 1.)


def main():
    assert seal()==pd.read_csv(ROOT/'results/S751/seal.csv').to_dict('records')[0]
    mv.seal(mv.CB,True)
    data=list(map(one,IDS));READ.mkdir(exist_ok=True)
    a,b=[pd.DataFrame([q for v in data for q in v[k]])for k in range(2)]
    a.to_csv(READ/'pre.csv',index=False);b.to_csv(READ/'all.csv',index=False)
    early=[]
    for m,r in a.groupby('method'):
        early.append(dict(method=m,people=len(r),credit28=r.credit28.mean(),credit10=r.credit10.mean(),
                     **r[['queries','present','hits28','hits10','before_support','aligned_support']].sum().to_dict()))
    rows=[];rep=[]
    for arm in [0,1,-1]:
        v=b if arm==-1 else b[b.arm==arm]
        for m,r in v.groupby('model'):
            rows.append(dict(arm=['primary','reverse','all'][arm],model=m,people=len(r),
                      **r.loc[:,'queries':'false_rejections'].sum().to_dict(),
                      **r.loc[:,'all_credit':'brier'].mean().to_dict()))
        sub=v.pivot(index='i',columns='model',values=['all_credit','nll'])
        rep.extend([dict(arm=arm,**describe('joint_minus_eye',sub.all_credit.joint-sub.all_credit.eye)),
                    dict(arm=arm,**describe('loss_reduction',sub.nll.eye-sub.nll.joint))])
    before=a.pivot(index='i',columns='method',values=['credit28','credit10'])
    tests=[describe('pre_minus_previous_28',before.credit28.pre-before.credit28.previous),
           describe('current_minus_pre_10',before.credit10.current-before.credit10.pre)]
    for t in rep[:2]:
        tests.append({k:v for k,v in t.items()if k!='arm'})
    for r,p in zip(tests,holm([v['p']for v in tests])):r['holm']=p
    assert a[a.method=='current'].present.sum()==891
    qc=pd.read_csv(ROOT/'results/S745/board.csv').set_index('arm')
    np.testing.assert_allclose(before.credit10.current.mean(),qc.loc['eye','full_credit'])
    tab(751,'primary',tests);tab(751,'early',early);tab(751,'choices',rows)
    tab(751,'effects',[{k:v for k,v in t.items()if k!='p'}for t in rep])
    tab(751,'readout',[digest(list(READ.glob('*')))])
    print(pd.DataFrame(tests).round(6).to_string(index=False))
    print(pd.DataFrame(early).round(5).to_string(index=False))
    print(pd.DataFrame(rows).query('arm=="all"').round(4).to_string(index=False))


if __name__=='__main__':main()
