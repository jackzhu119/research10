"""S508. Paired gains, losses and same-size expectations in independent acquisitions."""
import numpy as np
import pandas as pd
from first_order import BASE,tab
from external_readout import BNCI,old_bnci,OUT as BOLD
from prompt_calibration import DATA,OUT as NOLD,PEOPLE,ACQ,REPEATS,source_keys,calibrate
from instruction_positions import winner
from appliance_eeg import idx,interval,regularized_direction
from typing_cardinality import oracle

OUT=BASE/'s508out'


def decomposition(score,y,support):
    keep=support>0
    k=int(keep.sum())
    if k==0:raise ValueError('no donors')
    y=int(y)
    d=np.abs(score-score[y])
    if np.any((d>0)&(d<=1.e-10)):raise ValueError('tie range')
    wave=winner(score)[y]
    observed=winner(np.where(keep,score,-np.inf))[y]
    prior=winner(support)[y]
    expected=oracle(score,y,k)if keep[y]else 0.
    repair=observed-wave if keep[y]else 0.
    loss=wave if not keep[y]else 0.
    assert repair>=0 and abs(observed-wave-repair+loss)<1.e-14
    return dict(wave=wave,covered=int(keep[y]),prior=prior,size=k,observed=observed,repair=repair,
           loss=loss,net=repair-loss,expected=expected,net_expected=expected-wave,residual=observed-expected)


def trajectory(mask,flash):
    if mask.ndim!=2 or mask.shape[1]!=36 or len(flash)!=len(mask)or not np.isfinite(flash).all():
        raise ValueError('event panel')
    a=mask.astype(bool)
    if np.all(a.sum(1)==6):
        period=12
        group=np.arange(36)
        rows=np.equal.outer(np.arange(6),group//6)
        cols=np.equal.outer(np.arange(6),group%6)
        design=np.concatenate([rows,cols])
    elif np.all(a.sum(1)==1):
        period=72
        design=np.eye(36,dtype=bool)
    else:raise ValueError('unknown display')
    codes=(a[:,None]==design[None]).all(2)
    assert codes.sum(1).min()==codes.sum(1).max()==1
    m=len(design)
    if not np.all(codes.reshape(-1,m,m).sum(1)==1):raise ValueError('unbalanced roster')
    ends=list(range(period,len(a)+1,period))
    if not ends or ends[-1]<len(a):ends.append(len(a))
    hits=a.cumsum(0)
    vals=(a*flash[:,None]).cumsum(0)
    for j,n in enumerate(ends):
        assert np.ptp(hits[n-1])==0 and hits[n-1,0]==2*n//period
        scores=vals[n-1]/hits[n-1]
        yield n,2*n//period,scores


def emit(common,mask,flash,y,pool,ordered):
    for n,exp,z in trajectory(mask,flash):
        for name,h in [('any',pool),('position',ordered)]:
            yield dict(**common,flashes=n,appearances=exp,full=int(n==len(mask)),prior_type=name,
                        **decomposition(z,y,h))


def bnci(tag):
    allitems=list(old_bnci(tag))
    old=pd.read_csv(BOLD/(tag+'.csv'))
    ref=old[old.model=='eeg'].set_index(['person','number']).hit.to_dict()
    prior=old[old.model=='ordinal'].set_index(['person','number']).hit.to_dict()
    test=[q for q in allitems if q.stage==1]
    for p in sorted(set(v.person for v in test)):
        train=[q for q in allitems if q.person==p and q.stage==0]
        x=np.vstack([v.X for v in train]);y=np.concatenate([v.truth for v in train])
        w=regularized_direction(x,y)
        np.testing.assert_allclose(w,calibrate(x,y)[0],rtol=1.e-8,atol=1.e-8)
        other=[q for q in test if q.person!=p]
        vocab=np.bincount([v.y for v in other],minlength=36)
        for q in [e for e in test if e.person==p]:
            support=np.bincount([v.y for v in other if v.number==q.number],minlength=36)
            loc=dict(study=tag,person=p,number=q.number,ch=-1,repeats=len(q.A)//(12 if tag!='char'else 36))
            rows=list(emit(loc,q.A,q.X@w,q.y,vocab,support))
            for k,base in [('wave',ref),('prior',prior)]:
                assert abs(rows[-1][k]-base[p,q.number])<1.e-10
            yield from rows


def noble():
    keys=source_keys()
    ref=pd.read_csv(NOLD/'scores.csv.gz').set_index(['person','channels','repeats','position'])
    for p in PEOPLE:
        with np.load(DATA/f'test-{p:02d}.npz')as x,np.load(NOLD/f'wave-{p:02d}.npz')as q:
            for ch in ACQ:
                for rep in REPEATS:
                    prefix=f'{ch}_{rep}_'
                    v=np.stack([keys[i,(ch,rep)]for i in PEOPLE if i!=p])
                    vocab=np.bincount(v.ravel(),minlength=36)
                    for j,(a,z)in enumerate(zip(x[prefix+'physical'].reshape(5,-1),q[prefix+'flash'].reshape(5,-1))):
                        order=np.bincount(v[:,j],minlength=36)
                        group=np.arange(36)
                        mask=(a[:,None]==group[None]//6)|(a[:,None]==group[None]%6+6)
                        label=keys[p,(ch,rep)][j]
                        loc=dict(study='noble',person=p,number=j,ch=ch,repeats=rep)
                        rows=list(emit(loc,mask,z,label,vocab,order))
                        expected=ref.loc[p,ch,rep,j]
                        for left,right in [(rows[-1]['wave'],expected.wave),(rows[-1]['prior'],expected.repeated_position),
                              (rows[-2]['observed'],expected.wave_set),(rows[-1]['observed'],expected.wave_position)]:
                            assert abs(left-right)<1.e-10
                        yield from rows


def summary():
    OUT.mkdir(exist_ok=True)
    d=pd.DataFrame([*noble(),*(r for t in BNCI for r in bnci(t))])
    d.to_csv(OUT/'held.csv.gz',index=False)
    assert d.full.sum()==2*(600+144+60+60+40+10)
    metrics=['wave','prior','size','covered','observed','repair','loss','net','expected','net_expected','residual']
    result=[];stats=[];curves=[]
    for (study,kind),h in d.groupby(['study','prior_type']):
        for (plan,e),sub in h.groupby(['repeats','appearances']):
            curves.append(dict(study=study,prior_type=kind,repeats=plan,exposures=e,commands=len(sub),
                         people=sub.person.nunique(),**sub.groupby('person')[metrics].mean().mean().to_dict()))
        for name,v in [('two',h[h.appearances==2]),('full',h[h.full==1])]:
            a=v.groupby('person')[metrics].mean()
            I=idx(study,[0]*len(a),seed=508)
            meta=dict(study=study,prior_type=kind,budget=name,people=len(a),commands=len(v))
            result.append(dict(**meta,**a.mean().to_dict(),sacrificed=v.loss.sum()/v.wave.sum()if v.wave.sum()else np.nan,
                               correct=v.wave.sum(),supported=v.covered.sum(),gained=v.repair.sum(),lost=v.loss.sum()))
            for k in metrics:stats.append(dict(**meta,metric=k,**interval(a[k].to_numpy(),I)))
    tab(508,'curve',curves);tab(508,'endpoints',result);tab(508,'intervals',stats)
    t=pd.DataFrame(result)
    print(t[t.budget=='two'][['study','commands','prior_type','wave','prior','covered','observed',
                'size','expected','net','gained','lost']].round(4).to_string(index=False))


if __name__=='__main__':summary()
