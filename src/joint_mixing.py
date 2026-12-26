"""S403. Fixed predictions and a matched-label marginal-preserving diagnostic.
Every block serves as a focal block and appears with the same weight in the donor role.
"""
import sys
import numpy as np
import pandas as pd
from candidate_mixing import people,margins,key_matrix,pairs
from noise_pretraining import features,weights,argprob
from antisymmetric_lag import split
from appliance_eeg import interval,idx,hit,bits
from first_order import BASE,LCD,tab

OUT=BASE/'s403out'


def evaluate(G,F,p,g):
    with np.load(BASE/'s378out'/g/('%02d.npz'%p))as a:
        ids=np.array([list(a['key']).index(f.stream)for f in F])
        assert np.array_equal(a['answer'][ids],[v.cue-1 for v in F])
    Y=np.array([f.cue-1 for f in F])
    raw=[]
    for f in F:
        with np.load(BASE/'s383features'/g/(f.stream+'.npz'))as a:raw.append(a['sums'].astype(float))
    X=np.stack(raw)
    w,_=weights(4);o,e=split(w)
    rows=[]
    for y in np.unique(Y):
        use=np.flatnonzero(Y==y)
        n=len(use)
        if n<2:continue
        # Cartesian product includes the original diagonal for exact regression checks.
        i,j=np.indices((n,n))
        i=i.ravel();j=j.ravel()
        loc=key_matrix(i,j,y,4)
        x=X[use].reshape(-1,400,31)
        z=np.stack([features(x[r])[0]for r in loc])
        diag=i==j
        P=str(p)+'_'
        def route(name):return G[P+name][ids[use]].reshape(-1)[loc]
        scores=dict(eeg=route('frozen_real_eeg'),frozen=z@w,odd=z@o,even=z@e)
        coef={'frozen':(z@w)[...,None],'odd':(z@o)[...,None],'even':(z@e)[...,None],'empirical':z}
        for kind,h in coef.items():
            a=G[P+kind+'_w']
            q=G[P+kind+'_s']
            v=G[P+kind+'_h']
            b=kind+'_real_'
            eeg=route(b+'zero_lag')
            r=(h/q)@a[1:]
            score=eeg+r
            logit=(h/q)@v
            np.testing.assert_allclose(score[diag],route(b+'joint')[diag],atol=1e-7)
            np.testing.assert_allclose(logit[diag],route(b+'lag')[diag],atol=1e-7)
            scores['joint_'+kind]=score;scores['trained_'+kind]=logit
        rng=np.random.default_rng([403,LCD.index(g),int(p),int(y)])
        assigned=rng.permutation(n)
        conditions={'diagonal':(i==j),'mixed':(i!=j),'all':np.full(len(i),True),
                    'null_aligned':(j==assigned[i]),'null_mixed':(j!=assigned[i])}
        for name,score in scores.items():
            yq=np.full(len(score),y)
            H=hit(score,yq);B=bits(score,yq);M=margins(score,y)
            # A complete joint relabeling of source blocks within a stratum must be invisible.
            regrouped=score[diag][assigned]
            assert np.allclose(hit(regrouped,np.full(n,y)).mean(),H[diag].mean())
            def means(z):return {k:z[u].mean()for k,u in conditions.items()}
            h,l,m=means(H),means(B),means(M)
            if name=='eeg':
                assert abs(m['diagonal']-m['mixed'])<1e-8
            assert np.isclose(h['all'],(h['diagonal']+(n-1)*h['mixed'])/n)
            rows.append(dict(g=g,person=p,cue=y,n=n,pairs=n*(n-1),method=name,
                before=h['diagonal'],after=h['mixed'],change=h['diagonal']-h['mixed'],
                null_difference=h['null_aligned']-h['null_mixed'],margin_before=m['diagonal'],
                margin_after=m['mixed'],margin_change=m['diagonal']-m['mixed'],
                before_bits=l['diagonal'],after_bits=l['mixed'],bits_added=l['mixed']-l['diagonal']))
    return rows


def run(g):
    OUT.mkdir(exist_ok=True)
    with np.load(BASE/'s397out'/(g+'.npz'))as src:G=dict(src)
    results=[]
    for p,f in people(g):results.extend(evaluate(G,f,p,g))
    d=pd.DataFrame(results)
    d.to_csv(OUT/(g+'.csv'),index=False)
    print(g,d.groupby('method')[['before','after','change']].mean().round(4).to_string(),flush=True)


def summary():
    d=pd.concat([pd.read_csv(OUT/(g+'.csv'))for g in LCD])
    rows=[];paired=[]
    stats=['before','after','change','null_difference','margin_before','margin_after','margin_change',
           'before_bits','after_bits','bits_added']
    for g in [*LCD,'LCD']:
        a=d if g=='LCD'else d[d.g==g]
        p=a[stats].multiply(a.n,axis=0).groupby([a.g,a.person,a.method]).sum().divide(
                  a.groupby(['g','person','method']).n.sum(),axis=0)
        for m,x in p.groupby(level='method'):
            z=a[a.method==m]
            h=x.droplevel('method')
            I=idx(g,h.index.get_level_values('g'),seed=403)
            for stat in stats:
                meta=dict(g=g,method=m,stat=stat,subjects=len(x),blocks=z.n.sum(),pairs=z.pairs.sum())
                rows.append(dict(**meta,**interval(h[stat].to_numpy(),I)))
                if m!='eeg'and stat in ('before','after','change','bits_added'):
                    v=(h[stat]-p.xs('eeg',level='method')[stat]).to_numpy()
                    paired.append(dict(**meta,positive=int((v>1e-9).sum()),negative=int((v< -1e-9).sum()),
                              **interval(v,I)))
    tab(403,'performance',rows);tab(403,'versus_eeg',paired)
    print(pd.DataFrame(rows).query("g=='LCD'").pivot(index='method',columns='stat',values='estimate')
          [['before','after','change','null_difference','bits_added']].round(5).to_string())


if __name__=='__main__':
    for g in sys.argv[1:]:
        if g=='summary':summary()
        else:run(g)
