"""S721. Zero-label directions are built from source calibration and
recipient-disjoint donor calibrations only. Labelled controls remain separate.
Never read future responses from the choice or outcome files in this stage.
"""
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from lead_choice import (PLAN,VOTE,CHOICE,ASSESS,SCHEMES,weights,check,path,head,moments,
                       save,tab,BASE,ROOT,digest)
from lead_transfer import pairs,PAIRED,locked
from bipolar_choice import temporal_map,unit

OUT=BASE/'s721models'
ZERO=['reuse','mapped','donor_destination','donor_source','common','pooled']
LAB=['one','refit','fresh']
METHODS=ZERO+LAB


def cohorts():
    rng=np.random.default_rng(721)
    for g in PAIRED:
        directions=pairs(g)
        ids=np.array([s[1]for s,d in directions[0]])
        assert len(set(ids))==len(ids)and list(ids)==sorted(ids)
        order=rng.permutation(ids)
        fixed=set(order[:len(ids)//2])
        for group in directions:
            assert [s[1]for s,d in group]==list(ids)and all(s[1]==d[1] and s!=d for s,d in group)
            for s,d in group:
                for mode in ['split','loo']:
                    if mode=='split'and s[1]in fixed:continue
                    donors=[(a,b)for a,b in group if a[1]!=s[1] and (mode=='loo'or a[1]in fixed)]
                    assert len(donors)==(len(ids)-1 if mode=='loo'else len(ids)//2)
                    yield g,mode,s,d,donors


@lru_cache(None)
def cal(job):
    # S717 joins immutable calibration and later arrays for their checksum.
    # Retain only labelled calibration for use here.
    (n,k,r,a,y,_,_,_),_,ps=locked(job)
    with np.load(path(job,VOTE))as f:
        assert list(f['columns'])[-1]=='command'
        score=f['scores'][:,:,-1].mean(0)
        np.testing.assert_array_equal(ps,f['pairs'])
    with np.load(path(job,CHOICE))as f:
        pref=f['policy'][0,SCHEMES.index('command')]
        np.testing.assert_array_equal(pref,weights(score))
    with np.load(path(job,ASSESS))as f:
        # Only coefficients and pair ordering from calibration fits, no trial results.
        np.testing.assert_array_equal(f['pairs'],ps)
        w=f['weights'][:,:-1]
    with np.load(path(job,PLAN))as f:names=tuple(f['sites'])
    short=[];suff=[[],[],[]]
    for j,(l,h)in enumerate(ps):
        raw=a[:,l]-a[:,h]
        np.testing.assert_allclose(raw.mean(1),0.,atol=3e-8)
        coef,_=head(moments(raw,y))
        np.testing.assert_allclose(coef,w[j],atol=1.e-9,rtol=1.e-8)
        rms=np.sqrt(np.mean(raw*raw));assert rms>0
        for z,f in zip(suff,moments(raw/rms,y)):z.append(f)
        short.append(head(moments(raw[:n*r],y[:n*r]))[0])
    return dict(sites=names,pairs=ps,score=score,pref=pref,w=unit(w),one=unit(short),
                suff=tuple(map(np.stack,suff)))


def from_donors(s,donors):
    owner=cal(s)
    assert all(s[1]!=a[1]==b[1] for a,b in donors)
    for a,b in donors:
        for job in (a,b):
            assert cal(job)['sites']==owner['sites']
            np.testing.assert_array_equal(cal(job)['pairs'],owner['pairs'])
    x=np.stack([cal(a)['w']for a,b in donors])
    y=np.stack([cal(b)['w']for a,b in donors])
    u=temporal_map(x,y)
    np.testing.assert_allclose(u.T@u,np.eye(12)-1./12,atol=1e-10,rtol=0)
    assert np.mean((x@u-y)**2)<=np.mean((x-y)**2)+1e-12
    sums=[np.sum([cal(b)['suff'][j]for a,b in donors],axis=0)for j in range(3)]
    pooled=unit([head(z)[0]for z in zip(*sums)])
    common=weights(np.mean([cal(b)['score']for a,b in donors],axis=0))
    v=owner['w']
    q=unit(y.mean(0))
    methods=np.stack([v,v@u,q,unit(x.mean(0)),q,pooled])
    pref=np.stack([common if m=='common'else owner['pref']for m in ZERO])
    return methods,pref,u


def filename(mode,d,folder=OUT):
    return path(d,folder/mode)


def assemble(job):
    g,mode,s,d,donors=job
    zero,rank,m=from_donors(s,donors)
    target=cal(d)
    assert target['sites']==cal(s)['sites']
    np.testing.assert_array_equal(target['pairs'],cal(s)['pairs'])
    W=np.concatenate([zero,np.stack([target['one'],target['w'],target['w']])])
    Q=np.concatenate([rank,np.stack([cal(s)['pref'],cal(s)['pref'],target['pref']])])
    np.testing.assert_allclose(Q.sum(-1),1.,atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(W,axis=-1),1.,atol=1e-10)
    save(filename(mode,d),directions=W,policy=Q,methods=METHODS,source=s,rotation=m,
         donors=[a[1]for a,b in donors],pairs=target['pairs'])


def inventory(folder):
    return [dict(dataset=g,mode=mode,**digest([filename(m,d,folder)for a,m,s,d,_ in cohorts()
            if (a,m)==(g,mode)]))for g in PAIRED for mode in ('split','loo')]


def verify():
    assert inventory(OUT)==pd.read_csv(ROOT/'results/S721/seal.csv').to_dict('records')


def main():
    for f in [PLAN,VOTE,CHOICE,ASSESS]:check(f)
    with ProcessPoolExecutor(max_workers=3)as pool:list(pool.map(assemble,list(cohorts()),chunksize=48))
    tab(721,'seal',inventory(OUT))
    verify()
    print('Sealed',len(list(cohorts())),'calibration-only models by split and destination')


if __name__=='__main__':main()
