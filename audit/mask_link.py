"""S663. Independently replay visible-role constraints for actual keys."""
import numpy as np
from scipy.stats import rankdata
from mask_partition import CONFIG,SRC,LOCK,PART,FIELDS,check,tab


def link(g):
    n,k,R,_=CONFIG[g]
    for p,s in [(SRC,648),(LOCK,660),(PART,663)]:check(p/(g+'.npz'),s,'panel',g)
    with np.load(SRC/(g+'.npz'))as z:
        a=z['design'].reshape(-1,R,n,36).astype(np.int32)
        target=z['target'].astype(int)
        person=z['person']
    with np.load(LOCK/(g+'.npz'))as z:
        raw=z['margin'].reshape(-1,R,n)
        np.testing.assert_array_equal(person,z['person'])
    with np.load(PART/(g+'.npz'))as z:
        modes=z['mode'];records=z['records'];worst=z['worst']
        assert list(z['fields'])==FIELDS
    y=a[np.arange(len(target)),:,:,target]
    assert y.shape==(len(a),R,n)and np.all(y.sum(-1)==k)
    eq=(a==y[...,None]).all(2)
    def rank(h):
        r=rankdata(h,axis=2,method='average')
        v=(2*r*y).sum(2)-k*(k+1)
        return v.sum(1).astype(int)
    EEG=rank(raw)
    comparisons=len(a)*R*k*(n-k)
    report=[]
    for j,m in enumerate(modes):
        q={field:v for field,v in zip(FIELDS,records[:,j].transpose(1,0,2))}
        obs={field:v[np.arange(len(v)),target] for field,v in q.items()}
        # Distinct direct prediction: enumerate keys that agree with the visible label vector.
        # Equality tests use no held roles of the predicted repetition.
        if m=='none':allow=np.ones_like(eq)
        if m=='next':allow=np.roll(eq,-1,axis=1)
        if m=='others':
            allow=np.stack([eq[:,np.arange(R)!=i].all(1)for i in range(R)],axis=1)
        score=(a@allow[...,None].astype(np.int32))[...,0]
        size=allow.sum(-1)
        forced=(score==0)|(score==size[...,None])
        assert np.all((score[forced]>0)==y[forced])
        np.testing.assert_array_equal(rank(score),obs['twice'])
        np.testing.assert_array_equal(forced.sum((1,2)),obs['forced'])
        np.testing.assert_array_equal(forced.all(2).sum(1),obs['entire'])
        np.testing.assert_array_equal((size==1).sum(1),obs['unique'])
        np.testing.assert_array_equal(size.sum(1),obs['support'])
        assert obs['pairs'].sum()==comparisons
        total=y.size
        report.append(dict(panel=g,visibility=m,people=len(np.unique(person)),prompts=len(a),repetitions=len(y)*R,
            flashes=total,pairs=comparisons,universal=int(worst[:,j].sum()),uniform_forced=q['forced'].mean(1).sum()/total,
            actual_forced=int(forced.sum()),full_repetitions=int(forced.all(2).sum()),unique_key=int((size==1).sum()),mean_keys=size.mean(),
            count_auc=.5,mask_auc=obs['twice'].sum()/(2*comparisons),uniform_mask_auc=q['twice'].mean(1).sum()/(2*comparisons),
            eeg_auc=EEG.sum()/(2*comparisons)))
    return report


if __name__=='__main__':tab(663,'role',[row for g in CONFIG for row in link(g)])
