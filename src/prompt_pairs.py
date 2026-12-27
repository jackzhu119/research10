"""S504. Actual paired prompts. No permutation of labels between recordings."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from first_order import BASE,tab
from language_inputs import TAGS
from typing_effects import data,OUT as READY
from instruction_positions import winner
from reciprocal_auc import audit
from composition_scores import sign_test
from script_transfer import adjust
from appliance_eeg import idx,interval

OUT=BASE/'s504out'


def reciprocal_two(scores,labels):
    # Keep the same observed question. There are two assignments at each location.
    s=np.asarray(scores,float)
    target=np.asarray(labels)
    if s.ndim!=3 or s.shape[:2]!=target.shape or len(s)!=2:raise ValueError('two exposures per position')
    if target.dtype.kind not in 'iu'or (target<0).any()or (target>=s.shape[2]).any():raise ValueError('index')
    same=target[0]==target[1]
    if same.all():raise ValueError('no different assignments')
    j=np.flatnonzero(~same)
    u,v=target[:,j]
    d1=s[0,j,u]-s[0,j,v]
    d2=s[1,j,v]-s[1,j,u]
    return np.column_stack([d1,d2]),j


def half(x):
    return np.mean(.5+.5*np.sign(x))


def aligned(scores,labels,prior):
    n,k=scores.shape[1:]
    if prior.shape!=(n,k)or not np.array_equal((prior>0),np.eye(k)[labels].sum(0)>0):
        raise ValueError('donor overlap required')
    joint=k*(prior>0)[None,:,:]+rankdata(scores,axis=-1)
    row=[];equal=0
    for a in range(2):
        for j in range(n):
            y=np.arange(k)==labels[a,j]
            row.append((y,k*j+np.arange(k),dict(prior=prior[j],wave=scores[a,j],joint=joint[a,j])))
    q=audit(row)
    d,j=reciprocal_two(scores,labels)
    paired=half(d)
    swap=half(d.sum(1))
    retained=len(j)/(n*(k-1))
    expected=1-retained/2
    assert q['positive_support']==2*len(j)
    for x,y in [(q['retained'],retained),(q['maximum'],expected),
                (q['raw']['prior'],expected),(q['balanced']['prior'],.5),
                (q['balanced']['wave'],paired),(q['balanced']['joint'],paired)]:
        np.testing.assert_allclose(x,y,atol=2.e-13,rtol=0)
    i=np.arange(n)
    def score(p):
        return np.mean([winner(s)[i,t].mean()for t,s in zip(labels,p)])
    return dict(cells=k,packets=2*n,positions=len(j),covered=q['positive_support'],mass=q['retained'],
         prior_raw=q['raw']['prior'],wave_raw=q['raw']['wave'],joint_raw=q['raw']['joint'],
         prior_matched=q['balanced']['prior'],wave_matched=q['balanced']['wave'],joint_matched=q['balanced']['joint'],
         swap=swap,wave_hit=score(scores),joint_hit=score(joint),boost=score(joint)-score(scores))


def tasks(tag):
    a=data(tag)
    records=[]
    with np.load(READY/(tag+'.npz'))as store:
        for p in sorted(set(u.person for u in a)):
            pair=[j for j,x in enumerate(a)if x.person==p]
            assert len(pair)==2
            j,k=pair
            train=np.stack([u.label for u in a if u.person!=p])
            prior=np.eye(36)[train].mean(0)
            labels=np.stack([a[i].label for i in pair])
            scores=np.stack([store[f'{i}_scores']for i in pair])
            with np.load(READY/(tag+'.npz'))as true:
                for i in pair:
                    guess=winner(store[f'{i}_scores'])[np.arange(10),a[i].label]
                    np.testing.assert_allclose(guess,true[f'{i}_wave_hits'])
            m=aligned(scores,labels,prior)
            assert m['positions']==9 and m['packets']==20
            # Verify the common target score under exact additive perturbations.
            rng=np.random.default_rng([504,p]+list(tag.encode()))
            control=scores+rng.normal(size=(1,10,36))+rng.normal(size=(2,10,1))
            z1=reciprocal_two(scores,labels)[0].sum(1)
            z2=reciprocal_two(control,labels)[0].sum(1)
            np.testing.assert_allclose(z1,z2,atol=2.e-12,rtol=1.e-13)
            raw_equal=np.all(a[j].mask==a[k].mask,axis=(1,2))
            equal=int(raw_equal[labels[0]!=labels[1]].sum())
            records.append(dict(mode=tag,person=p,same_order=equal,**m))
    return records


def summary():
    rows=[r for t in TAGS for r in tasks(t)]
    v=pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    v.to_csv(OUT/'paired.csv',index=False)
    scores=[];tests=[]
    for tag,t in [('all',v),*v.groupby('mode')]:
        b=t.drop(columns=['mode']).groupby('person').mean()
        base=dict(mode=tag,people=len(b),full=t.packets.sum(),covered=t.covered.sum(),
             pairs=t.positions.sum(),same_order=t.same_order.sum(),retained=b.mass.mean())
        I=idx(tag,[0]*len(b),seed=504)
        for metric,u in b.items():
            if metric in ['same_order','cells','packets','positions','covered','mass']:continue
            x=u.to_numpy()
            scores.append(dict(**base,metric=metric,**interval(x,I)))
            if tag=='all'and metric in ('boost','wave_matched'):
                centered=x if metric=='boost'else x-.5
                pos,neg,p=sign_test(centered)
                tests.append(dict(metric=metric,people=len(b),pos=pos,neg=neg,p=p,**interval(centered,I)))
    for t,q in zip(tests,adjust([x['p']for x in tests])):t['holm']=q
    tab(504,'matched',scores);tab(504,'effects',tests)
    frame=pd.DataFrame(scores)
    print(frame.pivot(index='metric',columns='mode',values='estimate').round(5).to_string())
    print(frame[frame.metric=='wave_matched'].round(5).to_string(index=False))
    print(pd.DataFrame(tests).round(5).to_string(index=False))


if __name__=='__main__':summary()
