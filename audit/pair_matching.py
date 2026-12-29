"""S629. Keep the person, test run, mask and score fixed. Exchange rest only."""
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from rest_compare import read,assess,holm
from rest_ready import PRIMARY
from adjacency_source import transitions
from moment_apply import locked,OUT,MASKS
from rotation_decomposition import save

DST=BASE/'s629score'
ONE=np.flatnonzero([len(m)==6 for m in MASKS])
HEADS=['moments6','mdm6','moments7','mdm7','mdm14']
PARTS=['opposite','same','all']
DRAWS=49999


def inputs(k):
    y=read(k)[0]
    can,run,kind,dt=transitions(k,y)
    opposite=can&(y[1:]!=y[:-1]);same=can&~opposite
    assert opposite.any() and same.any()
    with np.load(OUT/'base'/(k+'.npz'))as q:
        v={}
        for h,j,ix in [('moments6',0,ONE),('mdm6',2,ONE),('moments7',0,[0]),('mdm7',2,[0])]:
            v[h]=(q['zero'][j,ix],q['ready'][j,ix],q['shift'][j,ix])
        wide=np.atleast_2d(q['wide_zero'])
        shifted=np.atleast_2d(q['wide_ready'])
        v['mdm14']=(wide,shifted,(wide-shifted).mean(1))
    return y,dict(opposite=opposite,same=same,all=can),v


def score(y,masks,raw,matched,donors,i):
    reference=raw>0
    feed=matched>0
    n=len(donors)
    common=(donors.sum(0)-donors[i])/(n-1)
    shifts=np.concatenate([donors,np.zeros_like(donors[:1]),common[None,:]])
    all_pred=raw[None,:,:]>shifts[:,:,None]
    np.testing.assert_array_equal(feed,all_pred[i])
    np.testing.assert_array_equal(reference,all_pred[n])
    correct=all_pred==y
    joint=correct[:,:,1:]&correct[:,:,:-1]
    eligible=masks['opposite']
    j=np.flatnonzero(eligible)
    left=raw[:,j+(y[j]==1)]
    right=raw[:,j+(y[j]==0)]
    feasible=left<right
    direct=(left[None]<=shifts[:,:,None])&(shifts[:,:,None]<right[None])
    np.testing.assert_array_equal(direct,joint[:,:,eligible])
    assert (direct<=feasible).all()
    values=np.stack([joint[:,:,masks[part]].mean((1,2))for part in PARTS])
    role_counts=np.array([masks[k].sum()for k in PARTS])
    np.testing.assert_allclose((values[:2]*role_counts[:2,None]).sum(0)/role_counts[-1],values[-1])
    return values,float(feasible.mean()),role_counts


def randomization(a,idx):
    # Each column is used exactly once per draw, same permutation across masks.
    n=len(a)
    means=a[np.arange(n),idx].mean(1)
    obs=np.trace(a)/n
    center=a.mean()
    p=(1+np.sum(abs(means-center)>=abs(obs-center)-1.e-13))/(len(idx)+1)
    return dict(expectation=center,observed=obs,permutation_p=p,
                null_lo=np.quantile(means,.025),null_hi=np.quantile(means,.975))


def study(name,keys,seed):
    u=list(map(inputs,keys))
    n=len(keys)
    rng=np.random.default_rng([629,seed])
    permutations=rng.permuted(np.broadcast_to(np.arange(n),(DRAWS,n)),axis=1)
    assert np.all(np.sort(permutations,axis=1)==np.arange(n))
    rows=[];saved={}
    for h in HEADS:
        pool=np.stack([v[h][2]for _,_,v in u])
        q=[score(y,g,*v[h][:2],pool,i)for i,(y,g,v)in enumerate(u)]
        rank=np.array([r[1]for r in q])
        durations=np.stack([r[2]for r in q])
        matrices=np.stack([r[0]for r in q])
        saved[h+'_ordered']=matrices
        saved[h+'_rank']=rank
        saved['eligible']=durations
        for k,part in enumerate(PARTS):
            a=matrices[:,k,:n];target=a.diagonal().copy()
            other=(a.sum(1)-target)/(n-1)
            ref=matrices[:,k,n];common=matrices[:,k,n+1]
            p=randomization(a,permutations)
            np.testing.assert_allclose(target.mean()-other.mean(),
                                     n*(p['observed']-p['expectation'])/(n-1),atol=1.e-13)
            info=dict(dataset=name,head=h,part=part,pairs=int(durations[:,k].sum()),
                      rank_ceiling=rank.mean()if part=='opposite'else np.nan)
            for label,w in [('other',other),('zero',ref),('common',common)]:
                row=dict(**info,reference=label,matched=target.mean(),comparator=w.mean(),
                         **assess(target-w,629))
                if label=='other':row.update(p)
                rows.append(row)
    save(DST/(name+'.npz'),**saved)
    return rows


def run():
    rows=[]
    for ds,keys in locked():
        if ds not in PRIMARY:continue
        rows+=study(ds,keys,PRIMARY.index(ds))
        print(ds,len(keys),flush=True)
    f=pd.DataFrame(rows)
    # Check every original intact mean against the unlinked historical outputs.
    old=pd.read_csv(ROOT/'results/S607/levels.csv')
    for ds in PRIMARY:
        for a,b in [('mdm14','wide'),('mdm7','keep')]:
            for part in PARTS:
                v=f[(f.dataset==ds)&(f['head']==a)&(f.part==part)&(f.reference=='zero')].iloc[0]
                oldrow=old[(old.dataset==ds)&(old.method==b)&(old.part==part)].iloc[0]
                np.testing.assert_allclose([v.matched,v.comparator],[oldrow.both,oldrow.old_both],atol=1e-10)
    primary=f[(f.part=='opposite')&(f.reference=='other')&(f['head'].isin(['mdm6','moments6']))].copy()
    assert len(primary)==6
    primary['holm']=holm(primary.permutation_p)
    tab(629,'effects',f);tab(629,'primary',primary)
    print(primary[['dataset','head','n','matched','comparator','mean','lo','hi','permutation_p','holm']].round(6).to_string(index=False))
    sel=(f.part=='opposite')&(f.reference=='other')&(f['head']=='mdm14')
    print(f.loc[sel,['dataset','head','n','mean','permutation_p']].round(6).to_string(index=False))


if __name__=='__main__':run()
