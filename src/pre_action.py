"""S146. Action history and a conditional design reference for pre-cue predictions.

The reference uses past *truth*. It is confined to evaluation. It is a
randomization null only under conditional uniformity of the remaining choices.
Neither a timing guarantee nor a causal inference follows from the decomposition.
"""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from scipy.linalg import helmert
from mi_four_eval import loads
from mi_four import fit
from multisite_source import sha,WIDE
from quota import winners
from stats_common import describe,holm

def reference(y,votes):
    y=np.asarray(y,dtype=int)
    k=votes.shape[-1]
    if len(y)!=len(votes) or len(y)%k or not (np.sort(y.reshape(-1,k),axis=1)==np.arange(k)).all():
        raise ValueError('Incomplete permutation')
    np.testing.assert_allclose(votes.sum(1),1.,atol=1.e-12)
    labels=np.eye(k)[y]
    assigned=labels.reshape(-1,k,k)
    allowed=1-(np.cumsum(assigned,axis=1)-assigned)
    ref=(allowed.reshape(-1,k)*votes).sum(1)/allowed.sum(2).ravel()
    actual=(labels*votes).sum(1)
    previous=votes[np.arange(len(y)),np.roll(y,1)]
    lag=(1-previous)/(k-1)
    lag[::k]=1/k
    np.testing.assert_allclose(ref[::k],1./k)
    np.testing.assert_allclose(ref[1::k],lag[1::k],atol=1.e-12)
    np.testing.assert_allclose(ref[k-1::k],actual[k-1::k])
    return actual,ref,previous,lag

def asym(c):
    h=helmert(14)
    r=h[:,WIDE.index('C4')];l=h[:,WIDE.index('C3')]
    return np.log((c@r)@r)-np.log((c@l)@l)

def partition(base):
    for ds,src,folder,tag,rh,lh in [
        ('HGD','hgd/HGD','hgd/Four145','task',0,1),
        ('MI4','s144/MI4','s144/Four144','same',1,0)]:
        dest=base/folder
        reg=pd.read_csv(dest/'receipts.csv')
        for p,v in loads(base/src):
            for d in ([1] if ds=='HGD' else [1,2]):
                sel=(reg.person==p)&(reg.day==d)
                z={}
                for name in ['pre',tag]:
                    row,=reg.loc[sel&(reg['split']==name)].itertuples()
                    f=dest/row.file
                    if sha(f)!=row.sha256 or f.stat().st_size!=row.bytes:raise ValueError
                    with np.load(f) as a:
                        z[name]=a['logits']
                        if name=='pre':train=a['train'];test=a['test']
                        else:
                            np.testing.assert_array_equal(train,a['train']);np.testing.assert_array_equal(test,a['test'])
                        np.testing.assert_array_equal(v['y'][test],a['y'])
                yield ds,p,d,v,train,test,z['pre'],z[tag],rh,lh

def adjacent(v,ix):
    assert np.all(np.diff(ix)==1)
    if 'sample' in v:
        delta=np.diff(v['sample'][ix])
        return np.r_[False,(delta>=3500)&(delta<=4000)]
    return np.r_[False,np.ones(len(ix)-1,bool)]

def compute(ds,p,d,v,train,test,pre,task,rh,lh,folder):
    prior=adjacent(v,train)
    tr=train[prior]
    model=fit(v['pre'][tr],v['y'][tr-1])
    recovery=model.predict(v['pre'][test])
    good=adjacent(v,test)
    y=v['y'][test];previous=np.roll(y,1)
    assert len(y)==160 and np.all(good[np.arange(len(y))%4!=0])
    first=np.arange(len(y))%4==0
    pred=winners(pre)
    actual,ref,prev,lag=reference(y,pred)
    low=winners(-pre)[np.arange(len(y)),previous]
    back=winners(recovery)[np.arange(len(y)),previous]
    direct=winners(task)[np.arange(len(y)),y]
    signal=asym(v['task'][test]);waiting=asym(v['pre'][test])
    keys=dict(dataset=ds,person=p,day=d)
    measures=dict(actual=100*actual,reference=100*ref,reference_gain=100*ref-25,
         residual=100*(actual-ref),total_gain=100*actual-25,
         lag_reference=100*lag,lag_residual=100*(actual-lag),
         current_top_is_previous=100*prev,current_bottom_is_previous=100*low,
         recovered=100*back,recovery_gain=100*back-25,task=100*direct)
    rows=[]
    for k,ix in [('first',first),('boundary',first&good),('later',~first),('all',np.ones_like(good))]+[
            (f'slot{i+1}',np.arange(len(y))%4==i) for i in range(4)]:
        out={}
        for m,val in measures.items():
            lagged=m.startswith(('current','recov'))
            out[m]=val[ix&good].mean() if lagged else val[ix].mean()
        def diff(a,b,select):
            u=a[select&(b==rh)];w=a[select&(b==lh)]
            return u.mean()-w.mean() if min(len(u),len(w)) else np.nan
        rows.append(dict(**keys,scope=k,events=ix.sum(),connected=(ix&good).sum(),
              repeat=((previous==y)&ix&good).sum(),**out,
              same_hand_task=diff(signal,y,ix),same_hand_pre=diff(waiting,y,ix),
              last_hand_pre=diff(waiting,previous,ix&good),last_hand_task=diff(signal,previous,ix&good)))
    global_error=np.max(abs(100*actual-25-measures['reference_gain']-measures['residual']))
    perms=np.unique(y.reshape(-1,4),axis=0,return_counts=True)
    diag=dict(**keys,events=len(y),orders=len(perms[0]),packets=len(y)//4,training=len(train),
              available=len(tr),test_connected=good.sum(),max_error=global_error)
    f=folder/f'{ds}-{p:03}-{d}.npz'
    np.savez_compressed(f,y=y,previous_available=good,history_scores=recovery,pre=pre,task=task,
        reference=ref,lag=lag,last_power=waiting,power=signal,train=tr,test=test,
        **{k:getattr(model,k) for k in ['r','w','b']})
    rec=dict(**keys,file=f.name,sha256=sha(f),bytes=f.stat().st_size)
    return rows,diag,rec

def summarize(t,a,dest):
    group=t.groupby(['dataset','scope'])
    per=t.groupby(['dataset','scope','person']).mean(numeric_only=True).reset_index()
    g=per.groupby(['dataset','scope'])
    report=g.mean(numeric_only=True).drop(columns=['person','day'])
    report['people']=g.person.size()
    report[['events','connected','repeat']]=group[['events','connected','repeat']].sum()
    report['repeat_rate']=report.repeat/report.connected
    report.to_csv(dest/'means.csv')
    print(report[['actual','reference','residual','lag_reference','current_top_is_previous',
           'current_bottom_is_previous','recovered','last_hand_pre','same_hand_task','repeat_rate']].round(3).to_string())
    checks=a.groupby('dataset')
    r=checks[['events','packets','training','available','test_connected']].sum()
    r['all_identities']=checks.max_error.max()
    r['orders_per_file']=checks.orders.mean();r['visits']=checks.day.size()
    r.to_csv(dest/'support.csv')
    tests=[]
    for (ds,scope),h in per.groupby(['dataset','scope']):
        for key in ('recovery_gain','total_gain','reference_gain','residual','lag_residual',
                    'same_hand_task','same_hand_pre','last_hand_pre','last_hand_task'):
            primary=(scope=='boundary' and key=='recovery_gain') or (scope=='later' and key in ('total_gain','reference_gain','residual'))
            v=h[key].dropna()
            if len(v)<2:continue
            tests.append(dict(dataset=ds,scope=scope,metric=key,primary=primary,**describe(v)))
    e=pd.DataFrame(tests);a=e.primary
    assert a.sum()==8
    e.loc[a,'holm']=holm(e[a].p)
    e.to_csv(dest/'effects.csv',index=False)
    print(e[a][['dataset','scope','metric','n','estimate','lo','hi','positive','negative','sign_p','holm']].round(5).to_string(index=False))

def run(base,folder,dest):
    folder.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
    t=[];checks=[];rec=[]
    for job in partition(base):
        z,diag,r=compute(*job,folder);t.extend(z);checks.append(diag);rec.append(r)
    pd.DataFrame(rec).to_csv(folder/'receipts.csv',index=False)
    summarize(pd.DataFrame(t),pd.DataFrame(checks),dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
