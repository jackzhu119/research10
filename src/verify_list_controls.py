"""S543 separate exposure from selection by holding the complete scores fixed."""
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from candidate_graph import designs,invariant,ceiling,radius_bound,rates
from list_controls import OUT,DRAWS
from appliance_eeg import interval,idx
from composition_scores import sign_test
from typing_packets import digest


def check():
    assert digest(list((OUT/'scores').glob('*.npz')))==pd.read_csv(ROOT/'results/S543/seal.csv').iloc[0].to_dict()


def evaluate(k):
    active,table=designs(21,3)
    part='pilot'if k==4 else 'held'
    with np.load(OUT/'scores'/f'{k:03d}.npz')as q:
        targets=np.r_[q['target0'],q['target1']]
        selectors=np.concatenate([q['selected0'],q['selected1']])
        np.testing.assert_array_equal(table['selected'][targets],(np.arange(21)==selectors[:,:,None]).any(1))
        for j,arm in enumerate(['real','shared','independent']):
            v=np.concatenate([q[arm+'0'],q[arm+'1']],axis=-2)
            if v.ndim==2:v=v[None]
            rng=np.random.default_rng([543,k,j,200])
            for mode,x in [('original',v),('permuted_scores',rng.permuted(np.broadcast_to(v,(DRAWS,len(targets),21)),axis=2))]:
                for design,C in table.items():
                    hit,auc=rates(x,C,active)
                    if design=='fixed':
                        np.testing.assert_allclose(hit.mean(-1),1/15,atol=1.e-15)
                        np.testing.assert_allclose(auc.mean(-1),.5,atol=1.e-15)
                    if design=='selected':assert np.all(hit.mean(-1)<=4/15+1.e-12)
                    a=np.arange(len(targets));b=targets-3
                    for draw,(s,t)in enumerate(zip(hit,auc)):
                        yield dict(part=part,person=k,arm=arm,mode=mode,rule=design,draw=draw,streams=len(a),
                                hits=s[a,b].sum(),top=s[a,b].mean(),auc=t[a,b].mean(),
                                alternative=s.mean(),alternative_auc=t.mean(),maximum=s.sum(1).max())


def run():
    check()
    active,table=designs(21,3)
    prob=active/15
    test=[]
    for key,G in table.items():
        h,o=ceiling(G,prob)
        v=-np.argsort(o)
        result=rates(v,G,active)[0].mean()
        assert abs(h-result)<1.e-12
        if key=='selected':assert abs(h-radius_bound(prob[active],3))<1.e-13
        test.append(dict(rule=key,possible=active.sum(),min_size=G[active].sum(1).min(),max_size=G[active].sum(1).max(),
               invariant=int(invariant(G,prob)),upper=h,attained=result))
    tab(543,'bound',test)
    a=pd.DataFrame([r for k in range(1,56)for r in evaluate(k)])
    a.to_csv(OUT/'comparisons.csv.gz',index=False)
    summary=[];diff=[]
    for (part,arm,mode),f in a.groupby(['part','arm','mode']):
        m=f.groupby(['rule','person']).mean(numeric_only=True).reset_index()
        piv=m.pivot(index='person',columns='rule',values='top')
        I=idx(part,[0]*len(piv),seed=543)
        info=dict(part=part,arm=arm,mode=mode,people=len(piv),draws=f.draw.nunique())
        for key,u in m.groupby('rule'):
            z=u.top.to_numpy()
            b=interval(z,I)
            summary.append(dict(**info,rule=key,streams=int(u.streams.sum()),hits=u.hits.sum(),**b,
                      pair_auc=u.auc.mean(),alternative=u.alternative.mean(),alternative_auc=u.alternative_auc.mean()))
        delta=(piv.selected-piv.fixed).to_numpy()
        p,n,_=sign_test(delta)
        diff.append(dict(**info,positive=p,negative=n,**interval(delta,I)))
    tab(543,'summary',summary);tab(543,'selection',diff)
    g=pd.DataFrame(summary)
    f=g[(g.part=='held')&(g['mode']=='original')]
    assert f[(f.arm=='real')&(f.rule=='selected')].hits.item()==255
    print(f[['arm','rule','hits','estimate','pair_auc','alternative','alternative_auc']].round(6).to_string(index=False))


if __name__=='__main__':run()
