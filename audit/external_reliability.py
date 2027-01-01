"""S749. Equal opportunities for review after an actual device selection."""
from external_alert import (np,pd,ROOT,BASE,tab,save,digest,tasks,read,filename,confirm,seal,
                            MODES,NAMES,CONDS,PANELS,review)
from scipy.stats import binomtest
from rest_compare import holm

OUT=BASE/'s749read'
EPS=1.e-12


def compare(d):
    w=int(sum(d>EPS));l=int(sum(d< -EPS))
    b=np.random.default_rng(749).choice(np.array(d),(20000,len(d))).mean(1)
    return dict(people=len(d),change=d.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975),
         better=w,worse=l,tied=len(d)-w-l,p=binomtest(w,w+l).pvalue if w+l else 1.)


def case(task):
    job,rows=task
    g,i,v,c=job
    y=np.stack([read(r,True)['cue']for r in rows['Test']])
    with np.load(filename(job))as z:
        r=z['risk'];issued=z['issued'];pred=z['predicted']
        np.testing.assert_array_equal(review(r),z['plans'])
        assert z['names'].tolist()==NAMES and z['modes'].tolist()==MODES
    err=y!=issued
    out=[]
    for t,window in enumerate(MODES):
        online=np.take_along_axis(pred[t],issued[:,:,None],2)[:,:,0]
        matched=np.take_along_axis(pred[t],y[:,:,None],2)[:,:,0]
        for k,n in enumerate(NAMES):
            a=r[t,k]
            q=review(a)
            pair=err[:,:,None]&~err[:,None,:]
            sign=a[:,:,None]-a[:,None,:]
            wins=((sign>0)+.5*(sign==0))*pair
            if n=='disagree':np.testing.assert_array_equal(1-online,a)
            out.append(dict(panel=g,person=i,session=v,condition=c,window=window,risk=n,
                sessions=1,runs=len(y),commands=y.size,errors=err.sum(),device_hits=y.size-err.sum(),
                replay_hits=matched.sum(),replay_matches=online.sum(),possible=err.any(1).sum(),
                caught=(q*err).sum(),false_alarm=(q*~err).sum(),pairs=pair.sum(),pair_credit=wins.sum(),
                review=(q*err).sum()/len(y),random=err.mean(),oracle=err.any(1).mean()))
    return out


def main():
    confirm()
    assert seal()==pd.read_csv(ROOT/'results/S749/seal.csv').to_dict('records')[0]
    a=pd.DataFrame([v for job in tasks()for v in case(job)])
    OUT.mkdir(exist_ok=True)
    a.to_csv(OUT/'cases.csv',index=False)
    v=a[(a.window=='complete')&(a.risk=='issued')]
    assert v.commands.sum()==1740 and v.errors.sum()==343
    groups=[];contrasts=[];primary=[]
    for (g,c,w),part in a.groupby(['panel','condition','window']):
        assert part.person.nunique()==(5 if g=='K'else 21)
        b=part.groupby(['person','risk']).review.mean().unstack()
        b['random']=part.groupby('person').random.mean()
        for m,q in part.groupby('risk'):
            totals=q.loc[:,'sessions':'pair_credit'].sum().to_dict()
            p=q.groupby('person').sum(numeric_only=True)
            p=p[p.pairs>0]
            groups.append(dict(panel=g,condition=c,window=w,risk=m,people=len(b),
                **totals,people_with_pairs=len(p),auc=(p.pair_credit/p.pairs).mean(),
                yield_mean=b[m].mean(),chance=b['random'].mean(),
                ceiling=q.groupby('person').oracle.mean().mean(),error_capture=totals['caught']/totals['errors']))
        for m in ['random','length','full','disagree','counts','shift']:
            d=b['issued']-b[m]
            r=dict(panel=g,condition=c,window=w,control=m,review=b.issued.mean(),
                   other=b[m].mean(),**compare(d))
            if g=='M'and m in ('random','length')and w=='complete':primary.append(r.copy())
            r.pop('p');contrasts.append(r)
    assert len(primary)==4
    for s,p in zip(primary,holm([t['p']for t in primary])):s['holm']=p
    tab(749,'primary',primary);tab(749,'contrasts',contrasts);tab(749,'groups',groups)
    tab(749,'readout',[digest(list(OUT.glob('*')))])
    print(pd.DataFrame(primary).round(5).to_string(index=False))
    print(pd.DataFrame(groups).query('risk=="issued"')[['panel','condition','window','runs','errors',
        'possible','caught','false_alarm','yield_mean','chance','auc']].round(4).to_string(index=False))


if __name__=='__main__':main()
