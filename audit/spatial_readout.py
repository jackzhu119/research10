"""S631. Test the role of the spatial operator separately from calibration mean."""
import numpy as np,pandas as pd
from spatial_exchange import sealed,COHORTS,HERE,MOTOR,BASE,DEST,tab
from pair_matching import randomization,DRAWS
from rest_compare import read,assess,holm
from rotation_decomposition import save

STORE=BASE/'s631score'
FACETS='agreement ba lower true_gain true_damage'.split()


def metrics(hit,y,teacher):
    exact=hit==y
    goal=teacher==y
    l=exact[...,y==0].mean(-1); r=exact[...,y==1].mean(-1)
    return dict(agreement=(hit==teacher).mean(-1),ba=(l+r)/2,lower=np.minimum(l,r),
                true_gain=(exact&~goal).mean(-1),true_damage=(~exact&goal).mean(-1))


def evaluate(ds,keys):
    n=len(keys);mismatch=[]
    rng=np.random.default_rng([631,COHORTS.index(ds)])
    permutation=rng.permuted(np.broadcast_to(np.arange(n),(DRAWS,n)),axis=1)
    prior=ds=='Lee2_test'
    samples=[];log=[]
    for i,k in enumerate(keys):
        y=read(k)[0]
        with np.load(HERE/(k+'.npz'))as z:
            assert int(z['index'])==i and int(z['n'])==len(y)
            hit=np.unpackbits(z['packed'],axis=-1,count=len(y),bitorder='little').astype(bool)
        assert hit.shape==(n+1+int(prior),7,len(y))
        with np.load(DEST/(k+'.npz'))as z:
            target=z['keep']>0
            np.testing.assert_array_equal(z['quiet']>0,hit[i])
            extras=[z['spline']>0,z['refit_paired']>0]
        more=np.concatenate([hit,np.stack(extras)])
        values=metrics(more,y,target)
        np.testing.assert_allclose(values['agreement']+values['true_gain']+values['true_damage'],1.)
        samples.append(values)
    matrices={f:np.stack([q[f]for q in samples])for f in FACETS}
    save(STORE/(ds+'.npz'),**matrices)
    for f,value in matrices.items():
        for site in ['all']+MOTOR:
            a=value.mean(2)if site=='all'else value[:,:,MOTOR.index(site)]
            square=a[:,:n];original=square.diagonal()
            other=(square.sum(1)-original)/(n-1)
            references=dict(peer=other,common=a[:,n],spline=a[:,-2],refit_paired=a[:,-1])
            if prior:references['past']=a[:,n+1]
            for label,v in references.items():
                row=dict(dataset=ds,site=site,metric=f,reference=label,
                         own=original.mean(),comparator=v.mean(),median=float(np.median(original-v)),
                         **assess(original-v,631))
                if label=='peer'and site=='all':row.update(randomization(square,permutation))
                log.append(row)
    return log


def run():
    rows=[]
    for ds,ks in sealed():
        rows+=evaluate(ds,ks)
    x=pd.DataFrame(rows)
    main=x[(x.site=='all')&(x.metric=='agreement')&(x.reference=='peer')&
          (x.dataset!='Lee2_test')].copy()
    assert len(main)==4
    main['holm']=holm(main.permutation_p)
    tab(631,'primary',main);tab(631,'effects',x)
    print(main[['dataset','n','own','comparator','mean','lo','hi','permutation_p','holm']].round(6).to_string(index=False))
    print((x[(x.site=='all')&x.metric.isin(['agreement','ba'])].pivot_table(
        index=['dataset','metric'],columns='reference',values='mean')*100).round(3).to_string())


if __name__=='__main__':run()
