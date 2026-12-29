"""S591: independent replication per person. Keep both visits in the same cluster."""
import numpy as np
import pandas as pd
from day_contrast import exact,contrast,mark,measures
from rest_compare import BASE,DEST,assess,holm,tab
from transport_blind import verified
from transport_score import STORE
from side_forecast import SAVE


def run():
    raw=[];visits=[];perm=[]
    for name,keys in verified('graz'):
        r=pd.read_csv(DEST/f'rest-{name}.csv')
        r=r[(r['head']=='full')&(r.support=='after')]
        b=pd.read_csv(DEST/f'weak-{name}.csv')
        b=b[b['head']=='full'].set_index('i')
        z=pd.read_csv(STORE/f'{name}.csv')
        p=pd.read_csv(SAVE/f'{name}.csv')
        p=p[(p['head']=='full')&(p.window=='all')].sort_values('i').set_index('i')
        assert len(keys)==len(p)==len(b)
        a=p.baseline.to_numpy();y=p.error_direction.to_numpy()
        perm.append(dict(dataset=name,n=len(a),
            p_exact_hit=exact(mark(a),mark(y)),
            p_exact_center=exact(a,p.balanced_center.to_numpy()),
            **measures(a,y)))
        for i,k in enumerate(keys):
            person=int(k.split('-')[1]);visit=int(k.split('-')[2])
            visits.append(dict(person=person,visit=visit,**p.loc[i].to_dict()))
            def record(arm,metric,reference,x,y):
                raw.append(dict(person=person,visit=visit,arm=arm,metric=metric,control=reference,
                    base=x,corrected=y,difference=y-x))
            ri=r[r.i==i].set_index('method')
            for j in ('ba','accuracy','lower','gap','auc'):
                record('rest',j,'zero',ri.loc['zero',j],ri.loc['rest',j])
            np.testing.assert_allclose(ri.loc['rest','ba'],b.loc[i,'cal_ba'])
            for j in ('weak','other'):
                record('rest',j,'zero',b.loc[i,'zero_'+j],b.loc[i,'cal_'+j])
            m=z[z.i==i]
            assert (m.groupby('method').size()==7).all()
            means=m.groupby('method')[['agree','ba']].mean()
            for ref,metric in [('paired_spline','agree'),('refit','ba')]:
                record('transport',metric,ref,means.loc[ref,metric],means.loc['paired_personal',metric])
    u=pd.DataFrame(raw)
    u.to_csv(BASE/'s591check'/'metric.csv',index=False)
    pooled=[]
    for (arm,key,ctl),g in u.groupby(['arm','metric','control']):
        assert len(g)==17
        x=g.groupby('person')[['base','corrected','difference']].mean()
        assert len(x)==9
        pooled.append(dict(arm=arm,metric=key,control=ctl,baseline=x.base.mean(),
          method=x.corrected.mean(),**assess(x.difference.to_numpy(),591)))
    out=pd.DataFrame(pooled)
    ix=out.metric.isin(['weak','lower'])|(out.arm=='transport')
    assert ix.sum()==4
    out.loc[ix,'holm']=holm(out.loc[ix,'p_sign'])
    tab(591,'paired',out)
    tab(591,'warnings',perm)
    print(out.round(6).to_string(index=False))
    paired=pd.DataFrame(visits).pivot(index='person',columns='visit',
          values=['baseline','error_direction','balanced_center']).dropna()
    assert len(paired)==8 and 4 not in paired.index
    ans=[]
    for key in ('balanced_center','error_direction'):
        ans.append(dict(outcome=key,**contrast(paired.baseline.to_numpy(),
          paired[key].to_numpy(),591,True)))
    tab(591,'delta',ans)
    print(pd.DataFrame(ans)[['outcome','n','r_delta','p_assign','correct','wrong']].to_string(index=False))
    print(pd.DataFrame(perm)[['dataset','n','correct','majority','p_exact_hit','p_exact_center']].to_string(index=False))


if __name__=='__main__':run()
