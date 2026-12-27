"""S440. Source-anchored, post hoc duration and configuration checks.

The timestamp corrections here read a response label and are diagnostics only.
Code provenance is evidence of a possible mechanism, not an attestation of
the build used for recording. No source file or resource is redistributed.
"""
import hashlib,sys
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from marker_inference import read,adjust
from marker_views import CFG
from neighbor_spans import tests,betas,auc
from calibration_checks import DEST as S438
from first_order import BASE,tab
from appliance_eeg import idx,interval
from composition_scores import sign_test

ROOT=BASE/'s440cfg'
OUT=BASE/'s440out'
REPO='Daeda88/BrainInvaders'
REF='fd321eec5c7a122d3cdf71fd73e7b6276842220b'
SHA={'Flash':'eb92b7d63d52ffae325af7c2b16ea597e642fff6','Target':'6c28b7b3c50cab75292d3db02cfd2f2c1b378d9c'}
URL='https://github.com/'+REPO+'/blob/'+REF+'/'
DIR='space-invader/Resources/Config/config_P300'
SHIFT=.15-.10
PROBS=np.arange(1,20)/20.


def verified(name):
    p=ROOT/(name+'.txt')
    b=p.read_bytes()
    options=[b]+([b[:-1]]if b.endswith(b'\n')else [])
    def digest(v):return hashlib.sha1(b'blob %d\0'%len(v)+v).hexdigest()
    assert SHA[name]in [digest(d)for d in options]
    return np.loadtxt(p,dtype=int)


def schedule_codes(x,t):
    assert x.ndim==1 and t.ndim==2 and t.shape[1]==2
    assert len(x)>=768 and len(t)>=8
    a=x[:768].reshape(64,12)
    q=t[:8].repeat(8,axis=0)
    assert np.all((q>=0)&(q<6))
    complete=np.all(np.sort(a,axis=1)==np.arange(12),axis=1)
    pair=np.all(np.sort(a[:,:6],axis=1)==np.arange(6),axis=1)&np.all(np.sort(a[:,6:],axis=1)==np.arange(6,12),axis=1)
    y=(a==q[:,0,None])|(a==q[:,1,None]+6)
    return a,y,dict(repetitions=len(y),valid=int(complete.sum()),ordered_families=int(pair.sum()),
             listed_flashes=len(x),listed_targets=len(t),positive=int(y.sum()))


def assess_config():
    provenance=[dict(source=URL+DIR+n+'Sequence.txt',blob_sha=sha,commit_utc='2015-05-25',role=n)for n,sha in SHA.items()]
    provenance.append(dict(source=URL+'Brain%20Invaders/Brain%20Invaders/SpaceInvadersBCI/GameScreen.cpp',
        blob_sha='79d8b4047249aba4e7f4ec90feb7ebfca3036b1b',commit_utc='2015-05-25',
        role='lines 45 92-183 267 457-467 554-589 638-689 917-935'))
    tab(440,'provenance',provenance)
    a,p,counts=schedule_codes(verified('Flash'),verified('Target'))
    r,m,z=read('bi2012')
    source=r[r.phase=='training']
    records=[];blocks=[];origin=[]
    for i in sorted(set(source.person)-{1,6,8}):
        with np.load(S438/('%02d.npz'%i))as obj:
            y=obj['training_status'].astype(bool)
        n=min(p.size,len(y))
        ok=y[:n]==p.ravel()[:n]
        clean=source.loc[source.person==i,'bad_segments'].item()==0
        records.append(dict(person=i,clean=clean,observed=len(y),matched_size=n,same=ok.sum(),
                 prefix=int(np.cumprod(ok).sum()),whole=int(n==len(y)==p.size and ok.all())))
        if not clean:continue
        assert len(y)==p.size
        y=y.reshape(64,12)
        # Fixed repetition origin. All nonidentity rotations are controls,
        # never used to find or align a purported experimental version.
        for j in range(64):
            pred=np.roll(p,j,axis=0)
            same=(pred==y).all(1)
            origin.append(dict(person=i,shift=j,equal_pairs=same.mean(),positive_recall=(pred&y).sum()/y.sum()))
        for group in range(8):
            sel=slice(group*8,group*8+8)
            u=p[sel];v=y[sel]
            literal=a[sel][v].reshape(8,2)
            # Post hoc necessary condition under ANY constant matrix mapping:
            # all eight presentations of a fixed target have the same two group IDs.
            stable=np.all(literal==literal[0])
            counts0=v.sum(0)
            blocks.append(dict(person=i,group=group,repetitions=len(u),pairs=(u==v).all(1).sum(),
                    flags=int((u==v).sum()),tp=(u&v).sum(),positives=v.sum(),stable=int(stable),
                    varied_slots=int((counts0>0).sum())))
    v=pd.DataFrame(records)
    v.to_csv(OUT/'calibration.csv',index=False)
    blocks=pd.DataFrame(blocks)
    blocks.to_csv(OUT/'cues.csv',index=False)
    alt=pd.DataFrame(origin)
    alt.to_csv(OUT/'rotations.csv',index=False)
    exact=alt[alt['shift']==0];rot=alt[alt['shift']!=0]
    assert blocks.person.nunique()==v.clean.sum()
    tab(440,'origin',[dict(**counts,clean_people=v.clean.sum(),all_people=len(v),
              exact_streams=v.whole.sum(),matched_groups=int(blocks.pairs.sum()),tested_groups=len(blocks)*8,
              correct_flags=blocks['flags'].sum(),evaluated_flags=blocks.repetitions.sum()*12,
              hits=blocks.tp.sum(),npos=blocks.positives.sum(),stable_codes=blocks.stable.sum(),
              cue_blocks=len(blocks),prefix_median=v.prefix.median(),prefix_max=v.prefix.max(),
              pair=exact.equal_pairs.mean(),positive_recall=exact.positive_recall.mean(),
              rotated_pair=rot.equal_pairs.mean(),rotated_positive=rot.positive_recall.mean(),
              uniform_positive=1/6)])
    tab(440,'cue_check',blocks.groupby('group',as_index=False).mean().drop(columns='person'))
    print('literal source pair, rotated pair',exact.equal_pairs.mean(),rot.equal_pairs.mean(),flush=True)


def analyze(g):
    r,m,z=read(g)
    rows=[];qrows=[]
    for phase,subset,j in tests(g,m,z):
        if subset!='no_pilot':continue
        if g=='bi2012' and phase=='clean_training':
            assert set(m.person[j]).isdisjoint({6,8})
        for who in np.unique(m.person[j]):
            ix=j[m.person.to_numpy()[j]==who]
            d=z['gaps'][ix];y=z['labels'][ix]
            B=betas(d*1000,y)
            assert B
            qrows.append(dict(phase=phase,person=who,segment='all',measurement='regression',**B,
                         from_minus50=B['from_ms']-50,sum_minus50=B['sum_ms']-50))
            for name,b in [('all',np.arange(11)),('first_half',np.arange(5)),('second_half',np.arange(6,11))]:
                Y=y[:,b];z0=d[:,b];slot=[];ac=[]
                x=z0[Y];u=z0[~Y]
                if not (len(x)and len(u)):continue
                for t in b:
                    q=y[:,t]
                    if q.any()and (~q).any():
                        slot.append(auc(d[:,t],q));ac.append(auc(d[:,t]-SHIFT*q,q))
                row=dict(phase=phase,person=who,segment=name,measurement='samples')
                qrows.append(dict(**row,n1=len(x),n0=len(u),target_mean_ms=x.mean()*1000,other_mean_ms=u.mean()*1000,
                  difference_ms=1000*(x.mean()-u.mean()),remaining_ms=1000*(x.mean()-u.mean()-SHIFT),
                  auc=np.mean(slot),shifted_auc=np.mean(ac),auc_change=np.mean(ac)-np.mean(slot),
                  w1=1000*wasserstein_distance(x,u),shifted_w1=1000*wasserstein_distance(x-SHIFT,u),
                  w1_difference=1000*(wasserstein_distance(x-SHIFT,u)-wasserstein_distance(x,u)),
                  floor_target=1000*x.min(),floor_other=1000*u.min()))
                if name!='all':continue
                # If x were independent U(0,1), truncating 5 exp(-5x) to [.05,1]
                # would yield a log-uniform density. This checks the complete law,
                # not just the incremental 50 ms assignment.
                for q in PROBS:
                    actual=np.quantile(x,q);baseline=np.quantile(u,q)
                    rows.append(dict(phase=phase,person=who,q=q,positive_ms=1000*actual,other_ms=1000*baseline,
                        difference_ms=1000*(actual-baseline),residual_ms=1000*(actual-baseline-SHIFT),
                        target_wait_ms=1000*(actual-.15),other_wait_ms=1000*(baseline-.10),
                        iid_wait_ms=50.*20**q))
    d=pd.DataFrame(qrows);p=pd.DataFrame(rows)
    d.to_csv(OUT/(g+'_timing.csv'),index=False);p.to_csv(OUT/(g+'_quantiles.csv'),index=False)
    scores=[];quant=[]
    for (phase,seg,mode),v in d.groupby(['phase','segment','measurement']):
        info=dict(g=g,phase=phase,segment=seg,people=len(v),measurement=mode)
        ii=idx(g,[g]*len(v),seed=440)
        for k in v.columns[4:]:
            if v[k].isna().all():continue
            y=v[k].to_numpy()
            assert np.isfinite(y).all()
            record=dict(**info,metric=k,**interval(y,ii))
            if k in ('auc','shifted_auc','auc_change','w1_difference','from_ms','to_ms','sum_ms','from_minus50',
                     'sum_minus50','difference_ms','remaining_ms'):
                p1,p2,pv=sign_test(y-(.5 if k in ('auc','shifted_auc') else 0))
                record.update(higher=p1,lower=p2,p=pv)
            scores.append(record)
    use=[q for q in scores if 'p'in q]
    for a,x in zip(use,adjust([q['p']for q in use])):a['holm']=x
    for (phase,q),v in p.groupby(['phase','q']):
        ii=idx(g,[g]*len(v),seed=440)
        for k in v.columns[3:]:
            quant.append(dict(g=g,phase=phase,q=q,metric=k,people=len(v),**interval(v[k].to_numpy(),ii)))
    tab(440,g+'_duration',scores);tab(440,g+'_quantiles',quant)
    print(pd.DataFrame(scores).query("segment=='all'and metric in ['from_ms','to_ms','sum_ms','sum_minus50','auc','shifted_auc','w1','shifted_w1','w1_difference']")[
           ['phase','people','metric','estimate','ci025','ci975','holm']].round(5).to_string(index=False))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for g in sys.argv[1:]:
        if g=='bi2012':assess_config()
        analyze(g)
