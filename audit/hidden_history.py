"""S774. Hide the position and current EEG. No cross-run windows."""
from collections import defaultdict
import sys
import numpy as np,pandas as pd
from cyclic_history import probe,split_max,history
from purged_train import BASE,ROOT,tab,save,FROZEN,ALL,GROUPS,files,path,splits,ROSTER
from purged_inputs import KEY
from dry_prepare import tasks,stamp,OUT as DRY,path as dry,KEY as DK
from typing_packets import digest
from layout_readout import correct,paired

OUT=BASE/'s774plans'
EVAL=BASE/'s774results'
FIELDS=['marginal','ordered','reordered','eeg','joint','known']


def cases():
    for g,i,v in ALL:
        # Each of the four Won test files has exactly seven commands.
        # All other test streams have one native phase per assessment.
        for n in (range(4)if g=='Won'else range(1)):
            yield g,i,v,n
    for i,k in tasks():
        with np.load(dry(i,k,DRY))as z:n=len(z['counts'])
        # 64 trials per native experimental run. No joining across runs.
        for j in range(0,n,64):
            yield k,i,0,j//64


def file(r):return OUT/('%s-%02d-%d-%02d.npz'%r)


def stamp_files():return digest([file(j)for j in cases()])


def sel(g,u):
    if g=='Won':return slice(7*u,7*u+7)
    if g in GROUPS:return slice(None)
    return slice(64*u,64*u+64)


def answers(z):
    g,i,v,u=z
    s=sel(g,u)
    if g in GROUPS:
        with np.load(path((g,i,v),KEY))as a:y=a['answer'].astype(int)
        if g=='Won':assert len(y)==28
    else:
        with np.load(dry(i,g,DRY))as r:n=r['counts']
        with np.load(dry(i,g,DK))as t:y=t['label'][-n.sum():][np.cumsum(n)-n]
    return y[s]


def score(z):
    g,i,v,u=z
    if g in GROUPS:
        with np.load(path((g,i,v),KEY))as a:m=a['design']
        with np.load(path((g,i,v),FROZEN))as a:
            assert a['heads'][0]=='oas'
            x=a['full'][0].reshape(m.shape[:2])
        b=np.einsum('ij,ijk->ik',x,m)
        np.testing.assert_array_equal(split_max(b),split_max((x[:,:,None]*m).sum(1)))
    else:
        with np.load(dry(i,g,DRY))as a:
            n=a['counts']
            b=a['scores'][0,np.cumsum(n)-n]
    return b[sel(g,u)]


def inputs():
    allkeys=list(cases())
    donors=defaultdict(lambda:defaultdict(list))
    for z in allkeys:
        g,i,v,u=z
        if g in GROUPS:
            donors[g,u,splits((g,i,v))][i].append(np.eye(36)[answers(z)])
    banks={}
    for (g,u,f),people in donors.items():
        a=np.stack([np.mean(r,axis=0)for r in people.values()]).mean(0)
        banks[g,u,f]=(a,set(people))
    report=[]
    for z in allkeys:
        g,i,v,u=z
        raw=score(z);n,k=raw.shape
        if g in GROUPS:
            arm=splits((g,i,v))
            p,refs=banks[g,u,1-arm]
            assert i not in refs and set(ROSTER[g][arm::2])==refs and len(p)==n
            nref=len(refs)
        else:
            with np.load(dry(i,g,DRY))as f:p=f['train_vote']
            arm=-1;nref=1
        assert n>=4
        x=np.arange(3,n)
        a=raw[x[:,None]-[3,2,1]]
        z0=probe(p,a,raw[x])
        # No absolute index is passed for the hidden condition. Relabeling
        # the donor origin must not affect a single history-only prediction.
        q=history(np.roll(p,1,axis=0),a)
        for h in ['marginal','ordered','reordered']:np.testing.assert_allclose(z0[h],q[h],atol=1.e-13)
        z0['known']=split_max(p[x%len(p)])
        probes=np.stack([z0[h]for h in FIELDS])
        phase=z0['phase'][np.arange(len(x)),x%len(p)]
        np.testing.assert_allclose(probes.sum(-1),1.,atol=1.e-12)
        save(file(z),names=FIELDS,part=arm,rows=x,phase_match=phase,estimate=probes,
             references=nref,table=p)
        report.append(dict(panel=g,runs=1,observed=n,not_enough_history=3,test=n-3,width=k,slots=len(p),ref=nref))
    df=pd.DataFrame(report)
    r=df.groupby('panel',as_index=False).agg(dict(runs='sum',observed='sum',not_enough_history='sum',
      test='sum',width='max',slots='max',ref='min'))
    assert r.observed.sum()==6426+5825
    tab(774,'plan',r.to_dict('records'));tab(774,'seal',[stamp_files()])
    print(r.to_string(index=False))


def evaluate():
    assert stamp_files()==pd.read_csv(ROOT/'results/S774/seal.csv').iloc[0].to_dict()
    rows=[]
    for z in cases():
        g,i,v,u=z
        with np.load(file(z))as a:
            assert a['names'].tolist()==FIELDS
            p=a['estimate'];x=a['rows'];arm=int(a['part']);phase=a['phase_match']
        y=answers(z)[x]
        a=p[:,np.arange(len(x)),y]
        for j in range(len(y)):
            rows.append(dict(panel=g,person=i,visit=v,run=u,arm=arm,at=int(x[j]),
               phase=phase[j],**dict(zip(FIELDS,a[:,j]))))
    d=pd.DataFrame(rows)
    EVAL.mkdir(exist_ok=True);f=EVAL/'results.csv';d.to_csv(f,index=False)
    perf=[];terms=[];tests=[]
    for g,b in d.groupby('panel'):
        m=b.groupby(['person','arm','visit'])[FIELDS+['phase']].mean().groupby(['person','arm']).mean().reset_index()
        for arm,j in [('both',m)]+([(str(a),w)for a,w in m.groupby('arm')]if g in GROUPS else []):
            rec=dict(panel=g,direction=arm,people=len(j),
                commands=len(b)if arm=='both'else int((b.arm==int(arm)).sum()))
            perf.append(dict(**rec,**j[FIELDS+['phase']].mean().to_dict()))
            if arm!='both':continue
            for key,ref in [('ordered','marginal'),('ordered','reordered'),('ordered','eeg'),
                            ('joint','eeg'),('ordered','known')]:
                entry=dict(**rec,decoder=key,control=ref,score=j[key].mean(),reference=j[ref].mean(),
                    **paired(j[key]-j[ref],774))
                if ref in ['marginal','reordered']:tests.append(entry.copy())
                entry.pop('p');terms.append(entry)
    assert len(tests)==20
    correct(tests)
    for k,rows in [('primary',tests),('effects',terms),('levels',perf),('readout',[digest([f])])]:tab(774,k,rows)
    q=pd.DataFrame(perf)
    print(q[q.direction=='both'].round(4).to_string(index=False))
    print(pd.DataFrame(tests).pivot(index='panel',columns='control',values='holm').round(6).to_string())


def verify():
    for d,k in [(FROZEN,'seal'),(KEY,'truth')]:
        assert files(d)==pd.read_csv(ROOT/f'results/S752/{k}.csv').to_dict('records')[0]
    q=pd.read_csv(ROOT/'results/S772/seal.csv').set_index('view')
    for d,k in [(DRY,'scores'),(DK,'truth')]:assert stamp(d)==q.loc[k].to_dict()


if __name__=='__main__':
    verify()
    if sys.argv[1]=='prepare':inputs()
    else:
        assert sys.argv[1]=='score'
        evaluate()
