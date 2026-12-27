"""S506. Full locked dose curve at fixed candidate exposure. No early-stopping optimization."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from first_order import BASE,tab
from language_inputs import TAGS,AUDIT
from typing_effects import data
from typing_personal import REGIMES,OUT as READY
from instruction_positions import winner
from prompt_pairs import reciprocal_two,half
from composition_scores import sign_test
from script_transfer import adjust
from appliance_eeg import idx,interval

OUT=BASE/'s506out'
ROT={'rc':12,'comb':11,'cb':18}


def all_doses(mask,z,period):
    c,e,k=mask.shape
    if e!=10*period or z.shape!=(e*c,)or mask.dtype!=bool:raise ValueError('incompatible rotation')
    x=mask.reshape(c,10,period,k)
    if np.any(x.sum(2)!=2):raise ValueError('exposure imbalance')
    num=(z.reshape(c,10,period,1)*x).sum(2)
    a=np.cumsum(num,axis=1).transpose(1,0,2)/(2*np.arange(1,11)[:,None,None])
    np.testing.assert_allclose(a[0],np.stack([np.take(v,np.where(m.T)[1]).reshape(k,2).mean(1)
             for m,v in zip(mask[:,:period],z.reshape(c,e))]),atol=1.e-13,rtol=1.e-13)
    return a


def assess(scores,labels,prior):
    if scores.shape[:2]!=labels.shape or scores.shape[1:]!=prior.shape:raise ValueError('shape')
    rows=np.arange(labels.shape[0])[:,None]
    j=np.arange(labels.shape[1])
    def correct(s):
        return winner(s)[rows,j,labels]
    keep=prior>0
    any_letter=keep.any(0)
    if not np.all(keep[j,labels]):raise ValueError('incomplete donor support')
    w=correct(scores)
    s=correct(np.where(any_letter,scores,-np.inf))
    p=correct(np.where(keep,scores,-np.inf))
    if np.any(w>s)or np.any(s>p):raise AssertionError('unexpected loss')
    cue=correct(np.broadcast_to(prior,scores.shape))
    char=correct(np.broadcast_to(any_letter,scores.shape))
    d,J=reciprocal_two(scores,labels)
    base=np.broadcast_to(prior,scores.shape)
    joint=rankdata(scores,axis=-1)+scores.shape[-1]*keep[None]
    matched=half(d)
    joint_matched=half(reciprocal_two(joint,labels)[0])
    prior_matched=half(reciprocal_two(base,labels)[0])
    assert matched==joint_matched and prior_matched==.5
    return dict(wave=w.mean(),limited=s.mean(),joint=p.mean(),set_only=char.mean(),position_only=cue.mean(),
         boost=(p-w).mean(),vocabulary=(s-w).mean(),position=(p-s).mean(),
         matched=matched,joint_matched=joint_matched,prior_matched=prior_matched,
         complete_gains=np.mean((p==1)&(w==0)),partial_gains=np.mean((p>w)&((p<1)|(w>0))),
         tied_wave=np.mean(winner(scores).max(-1)<1),tied_joint=np.mean(winner(np.where(keep,scores,-np.inf)).max(-1)<1),
         pairs=len(J),size=any_letter.sum())


def evaluate():
    ref=pd.read_csv(READY/'comparisons.csv')
    rows=[]
    for tag in TAGS:
        items=data(tag)
        with np.load(READY/(tag+'.npz'))as bank:
            for p in sorted(set(a.person for a in items)):
                pair=[j for j,a in enumerate(items)if a.person==p]
                train=np.stack([u.label for u in items if u.person!=p])
                prior=np.eye(36)[train].mean(0)
                labels=np.stack([items[i].label for i in pair])
                for regime in REGIMES:
                    t=[]
                    for j in pair:
                        a=items[j]
                        path=all_doses(a.mask,bank[f'{j}_{regime}_event'],ROT[tag])
                        np.testing.assert_allclose(path[-1],bank[f'{j}_{regime}_scores'],atol=1.e-13,rtol=1.e-13)
                        t.append(path)
                    for i,w in enumerate(np.stack(t,axis=1),1):
                        q=assess(w,labels,prior)
                        assert q['pairs']==9
                        rows.append(dict(mode=tag,person=p,dose=i,regime=regime,**q))
                    held=ref[(ref['mode']==tag)&(ref.person==p)&(ref.regime==regime)].iloc[0]
                    np.testing.assert_allclose([q['wave'],q['joint'],q['matched'],q['boost']],
                        [held.wave_hit,held.joint_hit,held.wave_matched,held.boost],rtol=0,atol=1.e-14)
    return pd.DataFrame(rows)


def run():
    OUT.mkdir(exist_ok=True)
    files=pd.read_csv(AUDIT/'packets.csv')
    length=[];elapsed=[]
    for tag,period in ROT.items():
        u=files[(files.phase=='free')&(files.condition==tag)]
        for i in range(1,11):
            n=i*period
            elapsed.append(dict(mode=tag,dose=i,exposure=2*i,flashes=n,seconds_evidence=(n-1)/8+.6,
                               all_free=len(u),at_least_n=(u.n>=n).sum(),supported_n=(u.kept>=n).sum()))
        for n,v in u.groupby('n'):
            length.append(dict(mode=tag,flashes=n,segments=len(v),min_supported=v.kept.min(),
                               max_supported=v.kept.max(),total_supported=v.kept.sum()))
    tab(506,'budget',elapsed)
    tab(506,'duration',length)
    v=evaluate()
    v.to_csv(OUT/'by_pair.csv',index=False)
    I=idx('all',[0]*11,seed=506)
    records=[];effects=[];tests=[]
    for mode,d in [('all',v),*v.groupby('mode')]:
        for regime,u in d.groupby('regime'):
            for i,h in [('average',u),*u.groupby('dose')]:
                b=h.drop(columns=['mode','regime','dose']).groupby('person').mean()
                assert len(b)==11
                base=dict(mode=mode,regime=regime,dose=i,people=len(b),commands=660 if mode=='all'else 220)
                records.append(dict(**base,**b.mean().to_dict()))
                for k in ['wave','limited','joint','boost','vocabulary','position','matched']:
                    delta=b[k].to_numpy()
                    t=dict(**base,metric=k,**interval(delta,I))
                    effects.append(t)
                    if mode=='all'and regime=='own_same_mode'and i==1 and k in ['boost','position']:
                        pos,neg,pval=sign_test(delta)
                        tests.append(dict(**t,pos=pos,neg=neg,p=pval))
    assert len(tests)==2
    for t,q in zip(tests,adjust([t['p']for t in tests])):t['holm']=q
    tab(506,'scores',records)
    tab(506,'effects',effects)
    tab(506,'primary',tests)
    p=pd.DataFrame(records)
    print(p[(p['mode']=='all')&p.dose.isin([1,10,'average'])][['regime','dose','wave','limited','joint',
             'boost','position','matched','tied_wave','size']].round(5).to_string(index=False))
    print(pd.DataFrame(tests).round(5).to_string(index=False))


if __name__=='__main__':run()
