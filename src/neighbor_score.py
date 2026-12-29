"""S597. Within-command comparison on the two coordinate-verified cohorts."""
import numpy as np
import pandas as pd
from guard_score import read,fits,truths,data,TAGS,BASE,ROOT,tab,assess,holm
from neighbor_votes import compare

OUT=BASE/'s597out'


def votes():
    d={(tag,int(a.person),int(a.prompt),0):a.label for tag in TAGS for a in data(tag)}
    rows=[];diag=[]
    for q in fits().itertuples():
        if q.panel not in ['Lee',*TAGS]or q.branch!='native'or q.head=='oas4':continue
        y=truths(q,d)
        z=read(q)
        for budget,stop in [('first',int(z['period'])),('full',q.slots)]:
            for j,target in enumerate(y):
                info=dict(panel=q.panel,person=q.person,file=q.key,budget=budget,ordinal=j,target=target)
                s,r=compare(z['layout'][j,:stop],z['scores'][0,j,:stop],z['tick'][j,:stop],target)
                diag.append(dict(**info,**s))
                rows.extend(dict(**info,**x)for x in r)
    assert len(diag)==2*(3744+660)and len(rows)==8*len(diag)
    return pd.DataFrame(rows),pd.DataFrame(diag)


def summary(v):
    results=[]
    for key,g in v.groupby(['panel','budget','region','match']):
        study,age,neighbor,rule=key
        info=dict(panel=study,budget=age,region=neighbor,match=rule,
                  primary=int(age=='full'and neighbor=='side'and rule=='exact'))
        support=g[g.supported>0]
        assert support.probability.notna().all()
        unit=support.groupby('person').probability.mean()
        stats=assess(unit-.5,597)if len(unit)else dict(n=0,p_sign=1.,mean=np.nan)
        scope=dict(people=g.person.nunique(),commands=len(g),commands_supported=len(support),
            targets_observed=g.target.nunique(),targets_supported=support.target.nunique(),
            neighbors=g.neighbors.sum(),neighbors_supported=g.eligible_neighbors.sum(),
            potential_pairs=g.available.sum(),pairs=g.pairs.sum(),ties=g.tie_count.sum(),
            max_cancellation_error=g.cancellation_error.max())
        results.append(dict(**info,**scope,probability=stats['mean']+.5,**stats))
    t=pd.DataFrame(results)
    primary=t.primary==1
    assert primary.sum()==4
    t.loc[primary,'p_holm']=holm(t.loc[primary,'p_sign'])
    tab(597,'pairs',t)
    print(t[primary][['panel','commands_supported','targets_supported','neighbors_supported',
          'pairs','probability','lo','hi','better','worse','p_holm']].round(5).to_string(index=False))


def errors(d):
    out=[]
    control=pd.read_csv(ROOT/'results/S596/endpoints.csv')
    for (study,k),a in d.groupby(['panel','budget']):
        m=control[(control.panel==study)&(control.branch=='native')&(control.metric=='choice')&
              (control['head']!='oas4')&(control.budget==k)]
        np.testing.assert_allclose(1-a.wrong.mean(),m.eeg.item(),atol=1.e-10)
        for r in ('side','diagonal','remote'):
            weight=a.wrong.sum()
            out.append(dict(panel=study,budget=k,region=r,people=a.person.nunique(),commands=len(a),
               mean_slots=a[r+'_slots'].mean(),mean_target_flashes=a[r+'_target_flashes'].mean(),
               wrong=weight,region_wrong=a[r+'_errors'].sum(),
               error_fraction=a[r+'_errors'].sum()/weight if weight else np.nan,
               error_slot_fraction=a.wrong@(a[r+'_slots']/35.)/weight if weight else np.nan,
               most_competitive=a[r+'_votes'].mean(),slot_fraction=a[r+'_slots'].mean()/35.))
    tab(597,'errors',out)


def run():
    v,d=votes()
    OUT.mkdir(exist_ok=True)
    for key,x in [('candidates',v),('decisions',d)]:x.to_csv(OUT/(key+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    errors(d);summary(v)


if __name__=='__main__':run()
