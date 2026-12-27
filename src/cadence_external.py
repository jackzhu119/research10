"""S493. Open sealed outputs. All estimands refer to commands, never pseudo-replicated flashes."""
import hashlib
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from appliance_eeg import idx,interval
from cadence_blind import OUT,DATA,MODES,GROUPS


def evaluate(result,perm,M,y):
    n=len(perm)
    assert len(result)==1+2*n and len(M)==n and M.ndim==2 and 0<=y<M.shape[1]
    first=result[0]
    seq=result[1:1+n]
    link=result[1+n:]
    k=M.shape[1]
    if first<0:
        if not (result==-1).all():raise ValueError('invalid abstention')
        path=False;complete=False;origin=False;credit=1/k;contains=np.nan
        hit=0
    else:
        origin=perm[first]==0
        path=(seq[0]>=0)
        assert np.array_equal(np.sort(np.r_[link,first]),np.arange(n+1))
        assert np.all(link!=np.arange(n))
        if path:
            assert np.array_equal(np.sort(seq),np.arange(n))
            np.testing.assert_array_equal(link[seq],np.r_[seq[1:],n])
        complete=path and np.array_equal(perm[seq],np.arange(n))
        A=M[perm[first]]
        contains=float(A[y])
        credit=contains/A.sum() if A.any()else 1/k
        physical=np.r_[perm,n][link][np.argsort(perm)]
        hit=int((physical[:-1]==np.arange(1,n)).sum())
    assert not complete or (origin and hit==n-1)
    return dict(available=int(first>=0),route=int(path),exact=int(complete),origin=int(origin),right=hit,
                successor=hit/(n-1),choice=credit,contains=contains,chance=1/k,origin_random=1/n,
                oracle_inclusion=float(M[0,y]),oracle_choice=float(M[0,y])/M[0].sum())


def verify():
    recorded=pd.read_csv(ROOT/'results/S493/seal.csv').set_index('group')
    for name in GROUPS:
        if hashlib.sha256((OUT/(name+'.npz')).read_bytes()).hexdigest()!=recorded.loc[name,'sha256']:
            raise ValueError('changed after seal')


def collect():
    verify()
    scores=[]
    for name in GROUPS:
        root=DATA/name
        with np.load(OUT/(name+'.npz'))as pred:
            for a in pd.read_csv(root/'panel.csv').itertuples():
                i=a.Index
                with np.load(root/'keys'/a.file)as z:
                    perm=z['permutation'];y=z['cue'].item();M=z['mask']
                    t=z['tick'];gaps=np.diff(t)
                d=pred[f'{i}_step'].item()
                meta=dict(dataset=name,tag=a.tag,person=a.person,packet=a.file,rate=a.rate,logged=a.logged,
                    supported=a.supported,first_available=int(a.first_retained),d=d,mingap=gaps.min(),maxgap=gaps.max(),
                    cadence_links=(gaps==d).sum(),regular=int((gaps==d).all()))
                for view,methods in MODES.items():
                    for method in methods:
                        result=pred[f'{i}_{view}_{method}']
                        scores.append(dict(**meta,signal=view,method=method,**evaluate(result,perm,M,y)))
    f=pd.DataFrame(scores)
    assert len(f)==2134*5
    f.to_csv(OUT/'commands.csv.gz',index=False)
    return f


def report():
    f=collect()
    count=[];effects=[];compare=[]
    prior=pd.read_csv(ROOT/'results/S398/coverage.csv')
    for (tag,view,method),d in f.groupby(['tag','signal','method']):
        n=d.person.nunique()
        meta=dict(tag=tag,signal=view,method=method,people=n,bags=len(d))
        same=d.supported==d.logged
        count.append(dict(**meta,rate=d.rate.min(),step_min=d.d.min(),step_max=d.d.max(),
            min_gap=d.mingap.min(),max_gap=d.maxgap.max(),constant=d.regular.sum(),at_cadence=d.cadence_links.sum(),
            logged=d.logged.sum(),supported=d.supported.sum(),first_available=d.first_available.sum(),
            originally_complete=same.sum(),available=d.available.sum(),paths=d.route.sum(),exact=d.exact.sum(),
            original_exact=d.exact[same].sum(),first=d.origin.sum(),edges=d.right.sum(),
            opportunities=d.supported.sum()-len(d),first_contains=d.contains.sum(min_count=1),nominal_contains=d.oracle_inclusion.sum()))
        who=d.groupby('person')[['exact','origin','successor','choice','contains','chance','oracle_inclusion',
                                  'oracle_choice','origin_random','route']].mean()
        I=idx(tag,[0]*n,seed=493)
        for k,u in who.items():
            if u.isna().all():continue
            assert u.notna().all()
            effects.append(dict(**meta,metric=k,**interval(u.to_numpy(),I)))
        if view=='recorded'and method=='previous'and tag in ('EP','SP_FF','SP_Inv'):
            v=prior.query("tag==@tag and view=='real' and method=='short'").iloc[0]
            assert len(d)==v.blocks and d.supported.sum()==v.events and d.logged.sum()==v.logged_events
            compare.append(dict(**meta,previous_full=v.full,current_full=d.exact.sum(),
                  previous_first=v.recovered,current_first=d.origin.sum()))
    tab(493,'counts',count)
    tab(493,'estimates',effects)
    tab(493,'parity',compare)
    print(pd.DataFrame(compare).to_string(index=False))
    print(pd.DataFrame(count).query("method=='integral' and signal=='recorded'")[
        ['tag','people','bags','step_min','min_gap','max_gap','constant','paths','exact','first','first_contains','nominal_contains']].to_string(index=False))
    print(pd.DataFrame(effects).query("metric in ['exact','successor','choice']").pivot(
        index='tag',columns=['signal','method','metric'],values='estimate').round(3).to_string())


if __name__=='__main__':report()
