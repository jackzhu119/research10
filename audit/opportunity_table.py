"""S616. Re-read issued actions and no-command trials, then compare rankings."""
from collections import Counter
from itertools import combinations
import numpy as np
import pandas as pd
from feedback_consistency import HERE,BASE,CHECK,tab
from tess_features import prepared
from opportunity import Counts,compare,collapsed
from rest_compare import assess
DEST=BASE/'s616opportunity'


def reconstruct(d):
    table=prepared(d)
    r=pd.read_csv(HERE/f'records{d}.csv')
    v=table[table.kind=='online'].set_index('code')
    assert len(r)==len(v)and set(v.index)==set(r.code)
    assert r.predicted_complete.all()and r.same_choice.all()and r.same_counts.all()
    n=[]
    for q in r.itertuples():
        with np.load(HERE/f'd{d}'/(q.code+'.npz'))as t,np.load(CHECK/f'd{d}'/(q.code+'.npz'))as g:
            np.testing.assert_array_equal(t['y'],g['y'])
            x=t['choice'];y=g['y'].astype(int)
            assert set(x)<={-1,0,1}and set(y)=={0,1}
            assert set(g['result'])<={2,3}
            np.testing.assert_array_equal(g['result']==3,x==y)
            a=Counts(int((x==y).sum()),int(((x>=0)&(x!=y)).sum()),int((x==-1).sum()))
            assert a==Counts(q.hits,q.miss,q.timeout)and a.n==q.trials
            n.append(dict(d=d,code=q.code,i=q.person,day=v.loc[q.code,'day'],link=q.link,
                unequal=q.different_criteria,prefix=q.prefix_predicts,identified=int(q.compatible==1),
                errors_same=q.errors_if_same,errors_cross=q.errors_if_cross,strict=q.predicted_strict,
                **a.rates()))
    return pd.DataFrame(n)


def state(b):
    return Counts(*(int(b[k].sum())for k in ['hits','wrong','timeout']))


def comparisons(r,level):
    counts=Counter()
    if level=='within_date':
        groups=[[Counts(x.hits,x.wrong,x.timeout)for x in w.itertuples()]for _,w in r.groupby('day')]
    else:groups=[[state(w)for _,w in r.groupby('day')]]
    for v in groups:counts.update(compare(a,b)for a,b in combinations(v,2))
    return {k:counts[k]for k in 'reversal same precision_tie success_tie both_tie undefined'.split()}


def audit():
    a=pd.concat([reconstruct(d)for d in (1,2,3,4)],ignore_index=True)
    DEST.mkdir(exist_ok=True)
    a.to_csv(DEST/'runs.csv',index=False)
    assert len(a)==751 and a.opportunities.sum()==15020 and a.i.nunique()==27
    summary=[];participant=[];ranks=[];allevents=[]
    panels=[('main',a[a.d==1]),('SCI',a[a.d==4]),('transfer',a[a.d.isin([1,4])]),
            ('transfer_exact',a[a.d.isin([1,4])&(a.link=='exact')]),
            ('returnees',a[a.d==2]),('single',a[a.d==3]),('all',a)]
    for label,w in panels:
        c=state(w)
        f=c.rates()
        assert abs(f['precision']*f['coverage']-f['success'])<1.e-13
        status=collapsed(c.hits,c.n)
        assert status['command_precision_min']<=f['precision']<=status['command_precision_max']
        meta=dict(panel=label,n=w.i.nunique(),runs=len(w),dates=len(w[['d','i','day']].drop_duplicates()))
        summary.append(dict(**meta,**f,wrong_given_nonhit=c.wrong/(c.wrong+c.timeout),
             no_commands=(w.issued==0).sum(),unique=w.identified.sum(),all_strict=w.strict.sum(),
             unequal=w.unequal.sum(),prefix=w.prefix.sum(),same_errors=w.errors_same.sum(),cross_errors=w.errors_cross.sum()))
        if label=='all':continue # repeated d2 people only counted in the file census
        p=pd.DataFrame([dict(i=i,**state(v).rates())for i,v in w.groupby('i')])
        p['precision_minus_success']=p.precision-p.success
        for metric in ['precision','coverage','success','errors','abstention','precision_minus_success']:
            q=p[metric].dropna()
            participant.append(dict(panel=label,metric=metric,available_people=len(q),**assess(q.values,616)))
        for level in ['within_date','between_dates']:
            u=pd.DataFrame([dict(i=i,**comparisons(b,level))for i,b in w.groupby('i')]).set_index('i')
            u['total']=u.sum(1)
            u['comparable']=u.reversal+u.same
            item={key:int(value)for key,value in u.sum().items()}
            rates={'all_pairs':u.total,'both_strict':u.comparable}
            for denom,div in rates.items():
                if not div.sum():continue
                stat=u.reversal[div>0]/div[div>0]
                ranks.append(dict(panel=label,level=level,denominator=denom,**item,
                    people_any=int((u.reversal>0).sum()),pooled=u.reversal.sum()/div.sum(),**assess(stat.values,616)))
            allevents.append(u.reset_index().assign(panel=label,level=level))
    pd.concat(allevents,ignore_index=True).to_csv(DEST/'pairs.csv',index=False)
    tab(616,'observed',summary);tab(616,'macro',participant);tab(616,'reversals',ranks)
    z=pd.DataFrame(summary)
    print(z[['panel','n','runs','opportunities','hits','wrong','timeout','precision','success','no_commands','prefix','unequal']].round(4).to_string(index=False))
    t=pd.DataFrame(ranks)
    print(t[(t.panel=='main')][['level','denominator','people_any','n','total','comparable','reversal','mean','lo','hi']].round(4).to_string(index=False))


if __name__=='__main__':audit()
