"""S659 matched reciprocal contamination controls and S659a locked supplement."""
import numpy as np,pandas as pd
import concurrent.futures as cf
from yagan_value import arrays,verify,save,BASE,tab,G,M
from yagan_signal import Y,digest
from fold_exposure import combine as tilt,predict,probe,pairs,summarize
from flash_lda import combine,head,moments,margin
from impact_value import stats,finish

OUT=BASE/'s659match'


def select(train,idx,rng):
    """One character pair at a time; held-fold labels have been redacted."""
    parts=[[],[]]
    for a,b in idx:
        for label in [0,1]:
            c=[u[train[u]==label]for u in [a,b]]
            n=min(map(len,c))
            for j,avail in enumerate(c):parts[j].append(rng.permutation(avail)[:n])
    ia,ib=[np.concatenate(items)for items in parts]
    assert np.intersect1d(ia,ib).size==0 and np.min(train[ia])>=0 and np.min(train[ib])>=0
    np.testing.assert_array_equal(np.bincount(train[ia]),np.bincount(train[ib]))
    return ia,ib


def read(i):
    hidden=arrays(i,'hidden')
    train=arrays(i,'training')
    gold=arrays(i,'assessment')
    y=gold['y'];ix=gold['index']
    bands=train['run']
    fold=hidden['fold'];observed=hidden['observed']
    x=np.full((len(y),train['x'].shape[2]),np.nan)
    x[ix]=train['x']
    return x,y,ix,bands,fold,observed,hidden['raw']


def fit(i):
    x,y,ix,run,fold,groups,raw=read(i)
    ids=ix.ravel()
    W=np.unique(run)
    st={j:moments(x[ix[run==j].ravel()],y[ix[run==j].ravel()])for j in W}
    a,b,d=[np.full(len(y),np.nan)for _ in range(3)]
    hard=np.zeros(len(y),np.int8)
    use=np.zeros(len(ix),bool)
    touched=np.zeros(len(y),int)
    kept=np.zeros(2,int);available=0;common=0;swaps=0
    for k in range(5):
        idx=ids[fold[ids]!=k]
        held=ids[fold[ids]==k]
        assert not np.intersect1d(idx,held).size
        d[held]=margin(head(moments(x[idx],y[idx])),x[held])
    for j in W:
        valid=np.flatnonzero(run==j)
        if len(valid)<2:continue
        pairs_in_run=valid[:len(valid)//2*2].reshape(-1,2)
        pair_ids=ix[pairs_in_run]
        use[pairs_in_run]=True
        base=combine(*(st[v]for v in W if v!=j))
        valid_ids=ix[valid].ravel()
        np.testing.assert_allclose(margin(head(base),x[valid_ids]),raw[valid_ids],rtol=0,atol=2.e-8)
        for k in range(5):
            rng=np.random.default_rng([659,i,int(j),k])
            buf=np.full(len(y),-1,np.int8)
            avail=pair_ids[fold[pair_ids]!=k]
            buf[avail]=y[avail]
            assert np.all(buf[fold==k]==-1)
            add=select(buf,pair_ids,rng)
            fits=[head(combine(base,moments(x[sub],buf[sub])))for sub in add]
            for z in range(2):
                test=pair_ids[:,z].ravel()
                test=test[fold[test]==k]
                assert not np.isin(test,np.concatenate(add)).any()
                assert not np.isin(add[1-z],pair_ids[:,z]).any()
                assert not np.isin(test,ix[run!=j]).any()
                a[test]=margin(fits[z],x[test]);b[test]=margin(fits[1-z],x[test])
                touched[test]+=1
                visible=np.full(len(y),-1,np.int8)
                visible[add[z]]=buf[add[z]]
                assert np.all(visible[fold==k]==-1)
                q,f,c=predict(visible,groups,G,2)
                assert c==0
                hard[test]=f[test]
                kept+=np.bincount(buf[add[z]],minlength=2)
                available+=int(np.sum(fold[pair_ids[:,z]]!=k))
                common+=int(base[0].sum())
                swaps+=1
    valid=ix[use]
    assert np.all(touched[valid]==1)and touched.sum()==valid.size
    assert np.isfinite(a[valid]).all()and np.isfinite(b[valid]).all()and np.isfinite(d[ids]).all()
    save(OUT/'fitted'/f'p{i:02d}.npz',use=use,exposed=a[valid],protected=b[valid],
        hard=hard[valid],event=d[ix],retained=kept,available=available,common=common,models=swaps)


def verification(write):
    fs=sorted((OUT/'fitted').glob('*.npz'))
    assert len(fs)==17
    t=digest(fs)
    if write:tab(659,'seal',[t])
    else:
        from yagan_signal import ROOT
        assert pd.read_csv(ROOT/'results/S659/seal.csv').iloc[0].to_dict()==t


def person(i):
    _,y,ix,run,fold,groups,raw=read(i)
    with np.load(OUT/'fitted'/f'p{i:02d}.npz')as a:m=dict(a)
    valid=ix[m['use']]
    a=m['exposed'];b=m['protected'];hard=m['hard']
    _,all_access,_=probe(y,groups,fold)
    q=all_access[valid]
    assert np.all(hard[hard!=0]==q[hard!=0])
    rows=dict(exposed=a,protected=b,augmented=tilt(b,q),same_labels=tilt(a,hard),
              matched_add=tilt(b,hard))
    k,value=pairs(y[valid],fold[valid],G,rows)
    np.testing.assert_array_equal(value[:,1,k.index('protected')+1],value[:,1,k.index('matched_add')+1])
    np.testing.assert_array_equal(value[:,1,k.index('exposed')+1],value[:,1,k.index('same_labels')+1])
    n=summarize(k,value)
    k2,rec=pairs(y[ix],fold[ix],G,dict(event=m['event'],run=raw[ix]))
    o=summarize(k2,rec)
    ledger=dict(people=1,matched=len(valid),excluded=len(ix)-len(valid),rows=valid.size,
          pairs=n['pairs'],within=n['within_pairs'],models=m['models'].item(),additional=int(m['retained'].sum()),
          positives=int(m['retained'][1]),available=m['available'].item(),common=m['common'].item(),
          all_forced=int((q!=0).sum()),matched_forced=int((hard!=0).sum()),
          exposure_errors=int(((hard!=0)&((hard>0)!=y[valid])).sum()),
          mismatched_training_counts=0,test_rows_used_for_training=0,
          flips=int(((a>0)!=(b>0)).sum()),flips_joint=int(((a>0)!=(tilt(a,hard)>0)).sum()),
          unmatched_pairs=o['pairs'])
    keep=dict(keys=k,all_keys=k2,counts=value,all_counts=rec)
    save(OUT/'readout'/f'p{i:02d}.npz',**keep)
    return ledger,{**n,**{'unmatched_'+k:r for k,r in o.items()},
          'flip_rate':ledger['flips']/valid.size,'flip_diagnostic':ledger['flips_joint']/valid.size}


def score():
    verification(False)
    a=[person(i)for i in range(2,19)]
    summary=pd.DataFrame([q[0]for q in a]).sum()
    t=pd.DataFrame([q[1]for q in a])
    tab(659,'coverage',[summary.to_dict()])
    res=[];pri=[]
    for x,y in [('exposed','protected'),('same_labels','exposed'),('matched_add','protected'),('augmented','protected'),
                ('cycle_exposed','cycle_protected'),('unmatched_event','unmatched_run'),
                ('unmatched_cycle_event','unmatched_cycle_run')]:
        z=stats(t[x]-t[y],659)
        row=dict(rule=x,reference=y,mean_rule=t[x].mean(),mean_reference=t[y].mean(),**z)
        if not pri:pri.append(row)
        res.append({k:v for k,v in row.items()if k!='p_sign'})
    tab(659,'effects',res);finish(659,pri)
    save(OUT/'summary.npz',names=t.columns.to_numpy(dtype=str),values=t.values)


if __name__=='__main__':
    import sys
    for k in ['hidden','training','assessment']:verify(k)
    if sys.argv[1]=='fit':
        with cf.ProcessPoolExecutor(3)as pool:
            list(pool.map(fit,range(2,19)))
        verification(True)
    elif sys.argv[1]=='score':score()
    else:raise ValueError()
