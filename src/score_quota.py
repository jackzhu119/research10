"""S530. Check hidden group decisions, fixed-count prediction and exact bound."""
from functools import lru_cache
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from pool_quota import OUT,digest
from quota_auc import ceiling,expected,known
from protected_projection import credit
from appliance_eeg import idx,interval
from composition_scores import sign_test
from script_transfer import adjust

expected=lru_cache(None)(expected)


def credit_score(z,y):
    a,b=credit(z,y)
    return a/b


def assess(r):
    j=r['index'];n=r['n'];k=r['k']
    file=f'{j:03d}.npz'
    with np.load(OUT/'calls'/file)as a:
        fold=a['part'];value=a['value'];bad=a['invalid'];grouped=a['grouped'];block=a['block']
    with np.load(OUT/'roles'/file)as a:y=a['y']
    with np.load(OUT/'keys'/file)as a:g=a['g']
    with np.load(OUT/'graphs'/file)as a:c,e=a['c'],a['e']
    G=len(np.unique(g))
    assert y.sum()==G*k and len(y)==G*n
    assert np.all(grouped==k/n)
    mapping=np.unique(np.c_[g,c],axis=0)
    pure_rows,mixed_rows=np.bincount(mapping[:,0]),np.bincount(mapping[:,1])
    same=(pure_rows==1)&(np.bincount(g,weights=(mixed_rows[c]==1))==n)
    errors=(g[e[:,0]]!=g[e[:,1]]).sum()
    pseudo=np.zeros(len(y),bool)
    rng=np.random.default_rng([530,j,3])
    for i in range(G):pseudo[rng.choice(np.flatnonzero(g==i),k,replace=False)]=True
    metrics=[];within=[];totals=np.zeros(5)
    for f in np.unique(fold):
        held=fold==f
        b=y[held];q=g[held]
        scored=value[held]
        np.testing.assert_equal(b.shape,(len(scored),))
        ref,invalid=known(y[~held],g[~held],q,n,k)
        assert not np.any(invalid)
        control,_=known(pseudo[~held],c[~held],c[held],n,k)
        a=np.bincount(q[b],minlength=G)
        d=np.bincount(q[~b],minlength=G)
        exact=ceiling(a,d)
        oracle=credit_score(ref,b)
        assert abs(oracle-exact)<1.e-12
        tests=[credit_score(scored[:,h],b)for h in (0,1)]
        null=credit_score(control,pseudo[held])
        mass=b.sum()*(~b).sum()
        totals+=np.array([oracle,*tests,1.,(a*d).sum()/mass])*mass
        metrics.append([*tests,oracle,null])
        for z in np.flatnonzero(a*d>0):
            use=q==z
            X=scored[use].T;u=b[use]
            within.append([np.mean((s[u,None]>s[None,~u])+.5*(s[u,None]==s[None,~u]))for s in X])
    closed,local,obs,mass,common=totals
    main=np.mean(metrics,0)
    sub=np.mean(within,0)
    return dict(**r,edges=len(e),cross=errors,complete=same.sum(),components=len(np.unique(c)),
             invalid_local=bad[:,0].sum(),invalid_group=bad[:,1].sum(),
             comparisons=len(within),local=main[0],inferred=main[1],reference=main[2],new_roles=main[3],
             within_local=sub[0],within_inferred=sub[1],group_held=.5,eligible_block_folds=len(np.unique(block)),
             ref_pair=closed/mass,local_pair=local/mass,inferred_pair=obs/mass,formula=expected(G,n,k),
             common=common/mass,pairs=int(mass),exact_pairs=closed,forecast=mass*expected(G,n,k))


def run():
    check=pd.read_csv(ROOT/'results/S530/seal.csv').iloc[0].to_dict()
    assert digest(list((OUT/'calls').glob('*.npz')))==check
    for r in pd.read_csv(ROOT/'results/S530/inputs.csv').to_dict('records'):
        folder=r.pop('view')
        assert digest(list((OUT/folder).glob('*.npz')))==r
    d=pd.read_csv(OUT/'panel.csv')
    tab0=pd.DataFrame([assess(r)for r in d.to_dict('records')])
    tab0.to_csv(OUT/'verifications.csv',index=False)
    summary=[];evidence=[];size=[]
    for name,g in tab0.groupby('tag'):
        keys=['local','inferred','reference','new_roles','within_local','within_inferred','group_held',
                'ref_pair','local_pair','inferred_pair','formula','common']
        p=dict(task=name,people=len(g),n=g.n.unique().item(),k=g.k.unique().item())
        summary.append(dict(**p,**g[keys].mean().to_dict(),pair_weighted=g.exact_pairs.sum()/g.pairs.sum(),
                           predicted_weighted=g.forecast.sum()/g.pairs.sum()))
        sizes=['windows','units','complete','edges','cross','components','invalid_local','invalid_group','comparisons']
        size.append(dict(**p,**g[sizes].sum().to_dict()))
        for key in ['local','inferred']:
            a=g[key].to_numpy()-.5
            pos,neg,prob=sign_test(a)
            I=idx(name,[0]*len(a),seed=530)
            evidence.append(dict(**p,method=key,**interval(a,I),positive=pos,negative=neg,p=prob))
    for a,v in zip(evidence,adjust([s['p']for s in evidence])):a['holm']=v
    tab(530,'coverage',size);tab(530,'auc',summary);tab(530,'effects',evidence)
    print(pd.DataFrame(summary)[['task','people','n','k','local','inferred','reference','new_roles',
             'within_local','within_inferred','ref_pair','formula']].round(6).to_string(index=False))
    print(pd.DataFrame(size).to_string(index=False))


if __name__=='__main__':run()
