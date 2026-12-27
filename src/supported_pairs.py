"""S546. Real-support alternatives, distinct from the S543 uniform hypothetical."""
import numpy as np
import pandas as pd
from first_order import BASE,tab
from appliance_eeg import interval,idx
from retained_alternatives import support,voter
from list_controls import OUT as ORIG
from verify_list_controls import check
from candidate_graph import designs,ceiling,rates,radius_bound
from gap_prior import evaluate_score

OUT=BASE/'s546out'
ACTIVE=(np.arange(21)>=7)&(np.arange(21)<=13)
BLOCKS=[(7,11),(8,12),(9,13)]


def matchings(eligible):
    if not eligible:return [()]
    targets=sorted(eligible)
    a=targets[0]
    return [((a,b),)+choice for b in targets[1:]if b-a>3
            for choice in matchings(set(targets)-{a,b})]


def protected(k,other):
    # Two alternatives only when both are in the recorded 15 for
    # either possible answer. Never insert data in this comparison.
    base=support(k);x=voter(k)
    day=[np.bincount([q for i,q,_ in base if i//20!=h],minlength=21)for h in (0,1)]
    donor=other
    for st,q,a in base:
        v=ACTIVE[a];members=a[v]
        if q==10:
            assert members.tolist()==[10]
            continue
        pair,=[b for b in BLOCKS if q in b]
        assert np.isin(pair,members).all()
        loc=np.searchsorted(a,pair)
        target=np.array(pair)==q
        for method,p in [('eeg',x[st,loc]),('donors',donor[list(pair)]),
                  ('opposite_half',day[st//20][list(pair)]),('early',-np.array(pair))]:
            value=evaluate_score(p,target)
            assert value['top']==value['auc']
            yield dict(part='pilot'if k==4 else 'held',person=k,stream=st,half=st//20,left=pair[0],answer=q,
                           side=0 if q==pair[0]else 1,method=method,auc=value['auc'])


def reciprocal(d,groups):
    """Retain the same directed mass on each side of each matched pair."""
    a=d.copy()
    c=a.groupby(groups+['side']).auc.agg(['mean','size']).unstack(fill_value=0)
    if len(c['size'].columns)<2:return np.nan,0
    weight=c['size'].min(axis=1)
    rows=c['mean'].mean(axis=1)
    return float((rows*weight).sum()/weight.sum())if weight.sum()>0 else np.nan,int(2*weight.sum())


def reference(k,prior,graphs):
    with np.load(ORIG/'scores'/f'{k:03d}.npz')as z:
        y=np.r_[z['target0'],z['target1']]
        u=np.arange(len(y));v=y-7
        for m in ['real','shared','independent']:
            x=np.concatenate([z[m+'0'],z[m+'1']],axis=-2)
            if x.ndim==2:x=x[None]
            for g,C in graphs.items():
                hit,auc=rates(x,C,ACTIVE)
                yield dict(part='pilot'if k==4 else 'held',person=k,arm=m,rule=g,streams=len(u),trials=len(x),
                       actual=hit[:,u,v].mean(),empirical_prior=(hit@prior).mean(),conditional=hit.mean(),
                       pair_auc=np.nanmean(auc[:,u,v]),informative=np.isfinite(auc[0,u,v]).sum(),
                       ceiling_uniform=ceiling(C,ACTIVE/7)[0],ceiling_loo=ceiling(C,np.r_[np.zeros(7),prior,np.zeros(7)])[0])


def run():
    check()
    assert matchings(set(range(7,14))-{10})==[tuple(BLOCKS)]
    c=designs(21,3)[1]
    observed=c['selected']&ACTIVE[None,:]
    assert (observed[ACTIVE].sum(1)==1).sum()==1
    assert not observed[10,np.arange(21)!=10].any()
    tables=dict(original=c['selected'],central15=c['fixed'],fixed7=np.broadcast_to(ACTIVE,(21,21)),eligible_retained=observed)
    for tag in ['original','eligible_retained']:
        assert abs(ceiling(tables[tag],ACTIVE/7)[0]-radius_bound(np.full(7,1/7),3))<1.e-13
    freqs=np.stack([np.bincount([q for _,q,_ in support(k)],minlength=21)for k in range(1,56)])
    pairs=[];ctrl=[]
    for k in range(1,56):
        other=freqs.sum(0)-freqs[k-1]
        np.testing.assert_array_equal(other>0,ACTIVE)
        pairs.extend(protected(k,other))
        ctrl.extend(reference(k,other[ACTIVE]/other.sum(),tables))
    OUT.mkdir(exist_ok=True)
    a=pd.DataFrame(pairs)
    a.to_csv(OUT/'observed.csv',index=False)
    b=pd.DataFrame(ctrl)
    b.to_csv(OUT/'controls.csv',index=False)
    f=freqs[np.arange(55)!=3]
    tab(546,'support',[dict(position=int(j+1),held=int(f[:,j].sum()),pilot=int(freqs[3,j]),partners=int(observed[j].sum()-1),
                                selected=int(j!=10))for j in np.flatnonzero(ACTIVE)])
    m=b.groupby(['part','arm','rule']).agg(people=('person','nunique'),streams=('streams','sum'),informative=('informative','sum'),
         observed=('actual','mean'),reference_loo=('empirical_prior','mean'),reference_uniform=('conditional','mean'),
         bound_uniform=('ceiling_uniform','mean'),bound_loo=('ceiling_loo','mean'),auc=('pair_auc','mean')).reset_index()
    tab(546,'reference',m)
    result=[]
    for (phase,name),z in a.groupby(['part','method']):
        total=40 if phase=='pilot'else 2160
        ordinary=z.groupby('person').auc.mean().to_numpy()
        for label,fields in [('unweighted',[]),('participant',['person','left']),('half',['person','left','half'])]:
            if fields:
                methods=[reciprocal(group,fields)for _,group in z.groupby('person')]
                v=np.array([s for s,w in methods if w])
                n=sum(w for _,w in methods)
                pooled,w=reciprocal(z,fields)
                assert w==n
                if len(v)>0 and (name in ['donors','early']or(name=='opposite_half'and label=='half')):
                    np.testing.assert_allclose(v,.5,atol=1.e-14)
            else:
                v=ordinary;n=len(z);pooled=z.auc.mean()
            if not len(v):continue
            stats=interval(v,idx(phase,[0]*len(v),seed=546))
            result.append(dict(part=phase,method=name,mass=label,people=len(v),evaluated=n,
                  originally_paired=len(z),total=total,coverage=n/total,pooled=pooled,**stats))
    tab(546,'comparison',result)
    print(m[(m.part=='held')&(m.arm=='shared')].round(5).to_string(index=False))
    print(pd.DataFrame(result).query("part=='held'").round(5).to_string(index=False))


if __name__=='__main__':run()
