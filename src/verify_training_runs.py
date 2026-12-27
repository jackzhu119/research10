"""Raw BNCI label and local-score check without using S530 graph for predictions."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from pool_quota import OUT as PRE,DATA
from panel_native import runs
from training_runs import profile,scores,counterfactual,stats
from appliance_eeg import interval,idx
from typing_packets import digest
from composition_scores import sign_test
from script_transfer import adjust

OUT=BASE/'s532out'


def native():
    cases={}
    for r in runs(BASE):
        if r.tag not in ('als','geo','matrix'):continue
        f=f'{r.tag}-{r.person:02d}-{r.run:02d}.npz'
        n=12*r.rep
        arrays=[]
        # Independent parser: one nonzero stimulus-onset segment per
        # event; native trial starts delimit commands. No inferred target mask.
        for a,b in zip(r.trial,np.r_[r.trial[1:],len(r.codes)]):
            x=r.codes[a:b];ix=np.flatnonzero((x!=0)&(x!=np.r_[0,x[:-1]]))
            if len(ix)!=n:raise ValueError('native trigger alignment')
            on=ix+a
            ids=r.codes[on].astype(int)-1
            y=r.target[on]
            assert y.sum()==2*r.rep and (y.reshape(-1,12).sum(1)==2).all()
            # All possible row/column prompt pairs, one true and 35 other identities.
            cs=np.array([(ids==u)|(ids==v)for u in range(6)for v in range(6,12)])
            assert (cs==y).all(1).sum()==1
            arrays.append((on,y,cs))
        cases[f]=arrays
    return cases


def loadcalls():
    if digest(list((PRE/'calls').glob('*.npz')))!=pd.read_csv(ROOT/'results/S530/seal.csv').iloc[0].to_dict():
        raise ValueError('predictions changed')
    d=pd.read_csv(PRE/'panel.csv')
    keys=pd.read_csv(DATA/'panel.csv')
    cases=native()
    results=[];jobs=[]
    for r in d[d.tag.isin(['als','geo','matrix'])].itertuples():
        j=r.index;n=r.n;k=r.k
        name=f'{j:03d}.npz'
        idx0=np.random.default_rng([530,j,0]).permutation(r.windows)
        with np.load(PRE/'calls'/name)as a:
            fold=a['part'];pred=a['value'];block=a['block']
            assert (a['grouped']==k/n).all()and not a['invalid'].any()
        with np.load(PRE/'graphs'/name)as a:e=a['e']
        lab=np.load(PRE/'roles'/name)['y']
        book=keys[(keys.tag==r.tag)&(keys.person.astype(str)==str(r.person))]
        assert len(book)==r.units
        ix=[];targets=[];options=[]
        for g,row in enumerate(book.itertuples()):
            t,y,m=cases[row.source][row.trial]
            with np.load(DATA/'keys'/row.file)as a:
                np.testing.assert_array_equal(a['tick'],t)
                ix.extend(g*n+a['permutation'])
            targets.append(y);options.append(m)
        rank=np.array(ix)[idx0]
        order=np.argsort(rank)
        np.testing.assert_array_equal(rank[order],np.arange(r.windows))
        y=np.stack(targets)
        np.testing.assert_array_equal(y.ravel(),lab[order])
        edges=rank[e[:,:2]]
        truth=np.arange(r.windows);truth=truth[truth%n!=n-1]
        np.testing.assert_array_equal(np.sort(edges[:,0]),truth)
        np.testing.assert_array_equal(edges[:,1]-edges[:,0],np.ones(len(truth),int))
        h=block[order].reshape(-1,n)
        assert (h==h[:,:1]).all()
        q=fold[order].reshape(-1,n)
        for i in range(len(q)):
            for v in np.unique(q[i]):
                sel=q[i]==v
                grouped=(k-y[i,~sel].sum())/sel.sum()
                assert (pred[order,1].reshape(-1,n)[i,sel]==grouped).all()
        ref=np.stack([scores(a,b,k)[0]for a,b in zip(y,q)])
        np.testing.assert_array_equal(ref.ravel(),pred[order,0])
        # Literal one-test implementation never reads a held role, even as
        # part of a canceling prefix sum. Count training contacts only.
        for i,(row,part)in enumerate(zip(y,q)):
            for h in range(n):
                a=h;b=h
                while a>0 and part[a-1]!=part[h]:a-=1
                while b<n-1 and part[b+1]!=part[h]:b+=1
                count=row[a:h].sum()+row[h+1:b+1].sum()
                assert ref[i,h]==(k-count)/(n-(b-a))
        results.append(dict(person=r.person,tag=r.tag,commands=len(book),verified=r.windows,arcs=len(e)))
        jobs.append((r.tag,r.person,j,y,q,np.stack(options)))
    return pd.DataFrame(results),jobs


def runperson(job):
    tag,person,j,y,q,options=job
    rng=np.random.default_rng([532,j])
    n=y.shape[1];k=int(y[0].sum())
    rows=[]
    for v,(a,b,m)in enumerate(zip(y,q,options)):
        rep,uniform=counterfactual(n,k,k//2,rng)
        for kind,labels in [('actual',a),('physical',m),('rotation',rep),('uniform',uniform)]:
            values=stats(labels,b,k)
            rows.append(dict(tag=tag,person=person,assignment=kind,command=v,**values))
    return rows


def summarize(d):
    out=[];tests=[]
    for tag,x in d.groupby('tag'):
        a=x.copy()
        a['credit']=a.auc*a.sets
        z=a.groupby(['assignment','person']).agg(units=('command','size'),credit=('credit','sum'),sets=('sets','sum'),
           deficit=('deficit','mean'),adjacent=('paired','mean'),random=('expected_uniform','mean')).reset_index()
        z['auc']=z.credit/z.sets
        t=z.pivot(index='person',columns='assignment',values='auc')
        for name,u in z.groupby('assignment'):
            out.append(dict(task=tag,assignment=name,people=len(u),commands=u.units.sum(),
                       sets=u.sets.sum(),within=u.auc.mean(),deficit=u.deficit.mean(),uniform_deficit=u.random.mean(),
                       adjacent=u.adjacent.mean()))
            if name=='actual':
                old=pd.read_csv(ROOT/'results/S530/auc.csv').set_index('task')
                assert abs(u.auc.mean()-old.loc[tag,'within_local'])<1.e-11
            else:
                v=(t.actual-t[name]).to_numpy()
                pos,neg,p=sign_test(v)
                I=idx(tag,[0]*len(v),seed=532)
                tests.append(dict(task=tag,comparator=name,people=len(v),**interval(v,I),positive=pos,negative=neg,p=p))
    for a,p in zip(tests,adjust([u['p']for u in tests])):a['holm']=p
    tab(532,'controls',out);tab(532,'paired',tests)
    print(pd.DataFrame(out).round(6).to_string(index=False))


def run():
    verify,jobs=loadcalls()
    assert verify.verified.sum()==68160
    OUT.mkdir(exist_ok=True)
    verify.to_csv(OUT/'check.csv',index=False)
    # Replication is limited by identical prompt and presentation scripts.
    scripts=[]
    for name in ('als','matrix','geo','matrix+geo'):
        selected=[x for x in jobs if x[0]in name.split('+')]
        y=np.concatenate([x[3]for x in selected])
        patterns=np.concatenate([x[5]for x in selected])
        layouts=len(set(u.tobytes()for u in patterns))
        roles=len(set(u.tobytes()for u in y))
        tuples=set((a.tobytes(),b.tobytes())for a,b in zip(patterns,y))
        transcripts=set((j[5].tobytes(),j[3].tobytes())for j in selected)
        scripts.append(dict(task=name,people=len(set(x[1]for x in selected)),units=len(y),layouts=layouts,
                    masks=roles,pairs=len(tuples),full_transcripts=len(transcripts)))
    tab(532,'designs',scripts)
    tab(532,'verified',verify.groupby('tag').agg(people=('person','size'),commands=('commands','sum'),
               equal=('verified','sum'),exact_edges=('arcs','sum')).reset_index())
    print('verified',verify.verified.sum(),flush=True)
    with ProcessPoolExecutor(3)as pool:
        d=pd.DataFrame([item for part in pool.map(runperson,jobs)for item in part])
    d.to_csv(OUT/'per_command.csv.gz',index=False)
    summarize(d)


if __name__=='__main__':run()
