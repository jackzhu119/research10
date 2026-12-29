"""S596. Freeze corrections, command votes and layouts before held scoring.

The providers reuse earlier processed files, including old full-population
quality checks. No key for the command to score enters forecast().
"""
import numpy as np
import pandas as pd
from first_order import tab,BASE,ROOT
from speller_blind import (OUT as OLD,FEATURE,FIRST,NATIVE,JOBS,OB,name,digest,
                           old_signature,codebook,seal as lee_seal,counts)
from matrix_views import load
from prompt_calibration import DATA as CAL,OUT as NOBLE,PEOPLE,ACQ,REPEATS,calibrate
from marker_inference import direction
from external_readout import BNCI,old_bnci
from appliance_eeg import regularized_direction
from typing_effects import data,score
from typing_personal import OUT as TYPING
from language_inputs import TAGS,DATA
from rotation_decomposition import save
from rank_guard import RankGuard

OUT=BASE/'s596out'
WEB={'rc':12,'cb':18,'comb':11}
METHODS=['eeg','prior','joint','mean','mean_joint','guard','guard_joint']
HEADS=('shrink32','oas4')


def lee():
    assert lee_seal()==pd.read_csv(ROOT/'results/S585/blind.csv').iloc[0].to_dict()
    assert digest(list(FEATURE.glob('*.npz')))==pd.read_csv(ROOT/'results/S585/feature_seal.csv').iloc[0].to_dict()
    assert digest(list((NATIVE/'mapping').glob('*.npz')))==pd.read_csv(
            ROOT/'results/S566/seal.csv').set_index('tag').loc['mapping'].to_dict()
    old=pd.read_csv(ROOT/'results/S570/seal.csv').set_index('kind')
    for a in old_signature():
        k=a.pop('kind')
        assert a==old.loc[k].to_dict()
    A=np.broadcast_to(codebook(),(36,60,36))
    for p,v in JOBS:
        if p<=2:continue
        tr=name(OB,p,v,'train');q=name(OB,p,v,'test')
        with np.load(NATIVE/'mapping'/tr)as z:
            flags=z['source_order'].reshape(33,60)
            take=np.argsort(z['source'])
        np.testing.assert_array_equal(flags,load('role',tr)['y'][take].reshape(33,60))
        with np.load(NATIVE/'mapping'/q)as z:t=z['t'].reshape(36,60)
        with np.load(OLD/q)as s,np.load(FIRST/'predictions'/q)as prev:
            np.testing.assert_allclose(counts(flags),s['personal'])
            for h in HEADS:
                if h=='shrink32':
                    w=s['w']
                    cal=np.load(FEATURE/tr)['x']@w
                    np.testing.assert_allclose(np.load(FEATURE/q)['x']@w,s[h].ravel())
                else:
                    w=prev['weight']
                    cal=(load('wave',tr)['x']@w)[take]
                    np.testing.assert_array_equal(prev['eeg'],s[h])
                meta=dict(panel='Lee',person=p,visit=v,head=h,setting=0)
                for branch in ['native','packet']:
                    valid=np.ones(36,bool)if branch=='native'else s['native_covered']
                    votes=s[h]if branch=='native'else s['native_'+h]
                    if branch=='packet':
                        assert not np.any(votes[~valid])
                        np.testing.assert_array_equal(votes[valid],s[h][valid])
                    yield dict(**meta,branch=branch),cal.reshape(33,60),flags,votes,A,12,t,valid


def external():
    for tag in TAGS:
        items=data(tag)
        with np.load(TYPING/(tag+'.npz'))as z:
            for j,a in enumerate(items):
                b,=[u for u in items if u.person==a.person and u.prompt!=a.prompt]
                assert b.key!=a.key
                w=direction([b.fit])
                cal=score(b,w)[1].reshape(10,-1)
                test=z[f'{j}_own_same_mode_event'].reshape(10,-1)
                np.testing.assert_allclose(score(a,w)[1],test.ravel(),rtol=1.e-9,atol=1.e-9)
                with np.load(DATA/'clock'/(a.key+'.npz'))as q:t=q['tick'].reshape(10,-1)
                meta=dict(panel=tag,person=int(a.person),visit=int(a.prompt),setting=0,head='oas',branch='native')
                yield meta,cal,b.Y.reshape(10,-1),test,a.mask,WEB[tag],t,np.ones(10,bool)
    for tag in BNCI:
        trials=list(old_bnci(tag))
        for p in sorted(set(v.person for v in trials)):
            tr=[a for a in trials if a.person==p and a.stage==0]
            ts=[a for a in trials if a.person==p and a.stage==1]
            X=np.vstack([a.X for a in tr]);y=np.stack([a.truth for a in tr])
            w=regularized_direction(X,y.ravel())
            np.testing.assert_allclose(w,calibrate(X,y.ravel())[0],rtol=1.e-8,atol=1.e-8)
            cal=(X@w).reshape(y.shape)
            test=np.stack([a.X@w for a in ts]);table=np.stack([a.A for a in ts])
            meta=dict(panel=tag,person=int(p),visit=0,setting=0,head='oas',branch='native')
            yield meta,cal,y,test,table,72 if tag=='char'else 12,None,np.ones(len(test),bool)
    for p in PEOPLE:
        with np.load(CAL/f'train-{p:02d}.npz')as a,np.load(CAL/f'test-{p:02d}.npz')as b,np.load(
                NOBLE/f'wave-{p:02d}.npz')as s:
            for ch in ACQ:
                w=s[f'w_{ch}']
                np.testing.assert_allclose(w,calibrate(a[f'X_{ch}'],a['y'])[0],atol=1.e-8,rtol=1.e-8)
                cal=(a[f'X_{ch}']@w).reshape(8,144)
                for rep in REPEATS:
                    stem=f'{ch}_{rep}_'
                    test=s[stem+'flash'].reshape(5,-1)
                    np.testing.assert_allclose(b[stem+'X']@w,test.ravel(),atol=1.e-8,rtol=1.e-8)
                    ix=b[stem+'physical'].reshape(5,-1,1)
                    choices=np.arange(36)
                    table=(ix==choices//6)|(ix==6+choices%6)
                    meta=dict(panel='noble',person=p,visit=rep,setting=ch,head='oas',branch='native')
                    yield meta,cal,a['y'].reshape(8,144),test,table,12,None,np.ones(5,bool)


def forecast(meta,cal,flags,scores,table,period,tick,valid):
    # Test-side inputs: raw scores, displayed incidences, physical clock for diagnostics
    # and pre-existing abstentions. No test targets or role flags.
    n,e=scores.shape
    assert e<=cal.shape[1]and table.shape==(n,e,36)
    assert valid.shape==(n,)and valid.dtype==bool and np.isin(table,[0,1]).all()
    fit=RankGuard.fit(cal,flags)
    prior=counts(flags)
    joint=cal+prior
    added=scores+prior[:e]
    other=RankGuard.fit(joint,flags)
    naive=RankGuard(cal.mean(0),0)
    naive_plus=RankGuard(joint.mean(0),0)
    # Verify additive invariance without rounding.
    np.testing.assert_allclose(other.beta,fit.beta,atol=1.e-11,rtol=0)
    np.testing.assert_allclose(other.offset-fit.offset,prior,atol=1.e-11,rtol=0)
    terms=[scores,np.broadcast_to(prior[:e],scores.shape),added,
           naive.apply(scores),naive_plus.apply(added),fit.apply(scores),other.apply(added)]
    Z=np.stack(terms)
    assert np.isfinite(Z).all()
    delta=float(max(abs(Z[3]-Z[4]).max(),abs(Z[5]-Z[6]).max()))
    assert delta<1.e-10
    # Mark abstentions neutral in every arm, including the prior.
    Z[:,~valid]=0
    out=dict(scores=Z,layout=table.astype(bool),valid=valid,offset=fit.offset,
             beta=fit.beta,prior=prior,cal_means=cal.mean(0),flags=flags,period=period)
    if tick is not None:
        assert tick.shape==scores.shape and (np.diff(np.sort(tick,axis=1),axis=1)>0).all()
        out['tick']=tick
    verr=[]
    for tag,L in [('first',period),('full',e)]:
        A=table[:,:L].astype(float)
        k=A.sum(1)
        assert np.ptp(k)==0 and k.min()>0
        if tag=='first':assert k.min()==2
        q=np.einsum('mnr,nrk->mnk',Z[:,:,:L],A)
        # Each stored command vote also computed as a separate single query.
        for i in np.flatnonzero(valid):
            np.testing.assert_allclose(q[5,i],fit.votes(scores[i,:L],A[i]),atol=1.e-10,rtol=1.e-12)
        np.testing.assert_allclose(q[6,valid],other.votes(added[valid,:L],A[valid]),atol=1.e-10,rtol=1.e-12)
        verr.extend([abs(q[3]-q[4]).max(),abs(q[5]-q[6]).max()])
        out[tag]=q
    assert max(verr)<1.e-10
    key='{panel}_{person}_{visit}_{setting}_{head}_{branch}'.format(**meta)
    save(OUT/'scores'/(key+'.npz'),**out)
    return dict(**meta,key=key,commands=n,events=n*e,aligned=valid.sum(),train_n=len(cal),
        slots=e,fit_slots=cal.shape[1],beta=fit.beta,prior_range=np.ptp(prior[:e]),
        rank_error=delta,vote_error=max(verr),constant_slots=int((np.ptp(flags.astype(int),axis=0)==0).sum()))


def signature():
    return digest([OUT/'fits.csv',*(OUT/'scores').glob('*.npz')])


def run():
    log=[]
    for provider in [lee,external]:
        for x in provider():log.append(forecast(*x))
    d=pd.DataFrame(log)
    assert not d.key.duplicated().any()
    d.to_csv(OUT/'fits.csv',index=False)
    stats=d.groupby(['panel','head','branch']).agg(people=('person','nunique'),records=('key','size'),
        commands=('commands','sum'),events=('events','sum'),aligned=('aligned','sum'),
        min_train=('train_n','min'),max_train=('train_n','max'),min_beta=('beta','min'),
        max_beta=('beta','max'),min_constant=('constant_slots','min'),max_constant=('constant_slots','max'),
        max_rank_error=('rank_error','max'),max_vote_error=('vote_error','max')).reset_index()
    assert d.loc[(d.branch=='native')&(d['head']!='oas4'),'commands'].sum()==3744+660+914
    tab(596,'calibration',stats)
    h=signature()
    tab(596,'seal',[h]);print(h)
    print(stats[['panel','head','branch','people','commands','aligned','max_vote_error']].to_string(index=False))


if __name__=='__main__':run()
