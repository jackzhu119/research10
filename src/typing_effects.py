"""S503. Exact transfer of a repeated physical sequence, separated from the copy index."""
from itertools import product
from types import SimpleNamespace
import numpy as np
import pandas as pd
from first_order import BASE,tab
from language_inputs import DATA,AUDIT,TAGS,digest
from instruction_positions import winner
from marker_inference import sufficient,direction
from rotation_decomposition import save
from appliance_eeg import interval,idx
from whole_run_inference import auc
from script_transfer import adjust

OUT=BASE/'s503out'


def data(tag):
    d=pd.read_csv(AUDIT/'files.csv')
    t=d[(d.phase=='copy')&(d.condition==tag)]
    x=[]
    for f in t.sort_values(['person','run']).itertuples():
        with np.load(DATA/'wave'/(f.key+'.npz'))as z:X=z['post']
        with np.load(DATA/'clock'/(f.key+'.npz'))as z:
            assert z['ok'].all() and np.array_equal(np.unique(z['trial']),np.arange(10))
            trial=z['trial']
        with np.load(DATA/'design'/(f.key+'.npz'))as z:
            A=z['display'].reshape(10,-1,36)
            Y=z['flags'];label=z['cue']
        assert len(Y)==len(X)and len(A)==len(label)==10 and (A.sum(1)==20).all()
        np.testing.assert_equal(A[np.arange(10),:,label].ravel(),Y)
        assert len(set(np.bincount(trial)))==1
        x.append(SimpleNamespace(tag=tag,person=f.person,prompt=f.prompt,key=f.key,
            signature=digest(A),mask=A,Y=Y,X=X,label=label,fit=sufficient(X,Y)))
    assert len(x)==22 and all(len({u.person for u in x if u.prompt==j})==11 for j in (0,1))
    return x


def matrix(items):
    h=np.array([a.signature for a in items])
    p=np.array([a.person for a in items])
    only=p[:,None]!=p[None,:]
    same=(h[:,None]==h[None,:])&only
    match=same.any(1)
    reference=np.where(match[:,None],same,only)
    if np.any(reference&~only):raise ValueError('subject overlap')
    if not reference.any(1).all():raise ValueError('no controls')
    return reference,match,only


def randomization(people,labels,ref):
    u,ix=np.unique(people,return_inverse=True)
    labels=np.asarray(labels,dtype=int)
    assert ref.shape==(len(labels),len(labels))
    assert np.all([set(labels[ix==j])=={0,1}and (ix==j).sum()==2 for j in range(len(u))])
    changes=np.array(list(product([0,1],repeat=len(u))))
    V=(1-2*(labels[None,:]^changes[:,ix]))
    score=V@ref.astype(int).T
    metric=(.5+.5*np.sign(score*V)).mean(axis=1)
    return metric


def constrained(s,K):
    return winner(np.where(K>0,s,-np.inf))


def design(reference,allusers,scores):
    # Command guesses never get the test header. Other users yield empirical priors.
    chosen=np.eye(36)[reference].sum(0)
    nominal=np.eye(36)[allusers].sum(0)
    def marginal(A):return np.tile(A.sum(0),(len(A),1))
    return dict(roster_position=winner(chosen),position=winner(nominal),roster_only=winner(marginal(chosen)),
        marginal=winner(marginal(nominal)),wave=winner(scores),wave_position=constrained(scores,nominal),
        wave_roster=constrained(scores,chosen),wave_set=constrained(scores,marginal(nominal)))


def score(z,weight):
    per=z.X.astype(float)@weight
    commands=(z.mask*per.reshape(10,-1,1)).sum(1)/20
    return commands,per


def run(tag):
    items=data(tag)
    ref,seen,allother=matrix(items)
    who=np.array([v.person for v in items])
    cues=np.stack([v.label for v in items])
    y=np.array([v.prompt for v in items])
    perm=randomization(who,y,ref)
    matched=(ref@np.eye(2)[y])
    # A transcript vote is based only on distinct other-person files with the exact physical array.
    bits=winner(matched)[np.arange(len(items)),y]
    assert abs(bits.mean()-perm[0])<1.e-12
    summary=dict(mode=tag,people=len(set(who)),files=len(items),unique_templates=len({x.signature for x in items}),
       with_donors=seen.sum(),ties=np.sum(bits==.5),success=bits.sum(),accuracy=bits.mean(),
       assignments=len(perm),null=perm.mean(),tail=np.mean(perm>=perm[0]))
    rows=[];bank=dict(permutation=perm)
    for j,a in enumerate(items):
        common=[b.fit for b in items if b.person!=a.person]
        nontarget=[b.fit for b in items if b.person!=a.person and b.prompt!=a.prompt]
        assert len(common)==20 and len(nontarget)==10
        s,logits=score(a,direction(common))
        c,event=score(a,direction(nontarget))
        v=design(cues[ref[j]],cues[allother[j]],s)
        v['wave_other_prompt']=winner(c)
        identical=(y==a.prompt)&allother[j]
        observed=np.eye(36)[cues[identical]].sum(0)
        v['prompt_position']=winner(observed)
        for k in ('scores','event','other_scores','other_event'):
            bank[f'{j}_{k}']={'scores':s,'event':logits,'other_scores':c,'other_event':event}[k]
        row=dict(tag=tag,person=a.person,key=a.key,prompt_index=a.prompt,prompt_success=bits[j],match=seen[j],
             raw_auc=auc(logits,a.Y),transfer_auc=auc(event,a.Y))
        for key,q in v.items():
            credit=q[np.arange(10),a.label]
            row[key]=credit.mean()
            bank[f'{j}_{key}_hits']=credit
        assert row['prompt_position']==1.
        rows.append(row)
    save(OUT/(tag+'.npz'),**bank)
    return summary,pd.DataFrame(rows)


def aggregate():
    tests=[];r=[];results=[];effects=[]
    for tag in TAGS:
        v,b=run(tag);tests.append(v);r.append(b)
    for t,q in zip(tests,adjust([x['tail']for x in tests])):t['holm']=q
    tab(503,'prompt',tests)
    data=pd.concat(r,ignore_index=True)
    data.to_csv(OUT/'byfile.csv',index=False)
    for key,v in data.groupby('tag'):
        d=v.drop(columns=['tag','key','prompt_index','match']).groupby('person').mean()
        I=idx(key,[0]*len(d),seed=503)
        for name,x in d.items():
            results.append(dict(mode=key,method=name,people=len(d),files=len(v),
                   credit=float(v[name].sum()*10)if name not in ['raw_auc','transfer_auc','prompt_success']else np.nan,
                   **interval(x.to_numpy(),I)))
        for left,right in [('roster_position','position'),('wave_roster','wave_position'),
                          ('wave_position','wave'),('wave_set','wave'),('wave','wave_other_prompt')]:
            effects.append(dict(mode=key,left=left,right=right,**interval((d[left]-d[right]).to_numpy(),I)))
    tab(503,'readout',results);tab(503,'effects',effects)
    print(pd.DataFrame(tests).round(4).to_string(index=False))
    print(pd.DataFrame(results).pivot(index='method',columns='mode',values='estimate').round(4).to_string())


if __name__=='__main__':aggregate()
