"""S473 descriptive decomposition of the already frozen assignment changes.
A localization error concerns an unordered pair in either ID family. The
orientation diagnostic holds the proposed pair fixed, including all 15
possible choices per family. Marginal and conditional outcomes are distinct.
"""
import hashlib
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from paired_choices import evaluate,orientation
from paired_exposure import exposures,by_pair
from appliance_eeg import idx,interval
from roster_score import OUT

def load():
    for row in pd.read_csv(ROOT/'results/S473/blind_receipt.csv').itertuples():
        assert hashlib.sha256((OUT/row.name).read_bytes()).hexdigest()==row.sha256
    with np.load(OUT/'blind.npz')as a:p=dict(a)
    with np.load(OUT/'inputs.npz')as a:x=dict(a)
    for k in ['source','ordinal','route']:np.testing.assert_array_equal(p[k],x.pop(k))
    return p,x

def run():
    p,x=load()
    a=exposures('bi2015b')
    np.testing.assert_array_equal(p['source'],a.source)
    np.testing.assert_array_equal(p['ordinal'],a.ix)
    route=p['route']
    np.testing.assert_array_equal(route,a.clean)
    ix=np.flatnonzero(a.good&(a.pair!=1)&(a.kind==2))
    m=np.isin(np.arange(len(route)),ix)
    y=a.role[ix]
    r=route[ix]
    u=np.take_along_axis(y,r.argsort(1),axis=1).reshape(-1,2,6)
    n,h=np.indices(u.shape[:2])
    f,g=[(u==k).argmax(2)for k in (1,2)]
    i,j=np.triu_indices(6,k=1)
    out=[];stats=[]
    ref=orientation(x['baseline'][ix],r)
    for name in ['baseline','explicit','clock','hidden','shared','disjoint']:
        signs=orientation(x[name][ix],r)
        diff=(signs!=ref)[:,:,i,j]
        if name!='hidden':assert not diff.any()
        correct=signs[n,h,f,g]
        fixed=((correct>0)+.5*(correct==0)).prod(1)
        for key in ['sum','difference']:
            new=p[key+'_'+name][ix]
            old=p[key+'_baseline'][ix]
            assert np.all(new.max((2,3))==1)and np.all(old.max((2,3))==1)
            same=((new+new.swapaxes(2,3))==(old+old.swapaxes(2,3))).all((2,3))
            flip=(new!=old).any((2,3))&same
            if name!='hidden':assert not flip.any()
            q=evaluate(new,y,r)
            joint=q['joint'];located=q['located']
            np.testing.assert_array_equal(joint,located*fixed)
            delta=(new!=old).any((1,2,3))
            assert np.array_equal(delta,(~same|flip).any(1))
            data=dict(joint=joint,located=located,attribution_if_locations_given=fixed,
                      location_error=1-located,attribution_after_location=located-joint)
            out.append(dict(rule=key,head=name,repetitions=len(ix),edits=delta.sum(),
                     changes_in_locations=(~same).any(1).sum(),only_role_change=(same.all(1)&delta).sum(),
                     switches_given_same_family=flip.sum(),all_fixed_pair_choices=diff.size,
                     changed_fixed_pair_choices=diff.sum(),changes_at_true_pairs=(correct!=ref[n,h,f,g]).any(1).sum(),
                     located=int(located.sum()),both=int(joint.sum()),location_error=int((1-located).sum()),
                     attribution_after_location=int((located-joint).sum())))
            v=by_pair(a,{k:np.bincount(ix,weights=q0,minlength=len(m))for k,q0 in data.items()},m)
            I=idx('pairs',[0]*len(v),seed=473)
            for field,t in v.items():
                stats.append(dict(rule=key,head=name,metric=field,pairs=len(v),**interval(t.to_numpy(),I)))
    tab(473,'allocation',out);tab(473,'allocation_scores',stats)
    print(pd.DataFrame(out).query("head in ['baseline','hidden','explicit','shared']").to_string(index=False))
if __name__=='__main__':run()
