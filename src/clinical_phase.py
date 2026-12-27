"""S513. Prepare label-separated predictions with no physical coordinates at the test scorer."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from typing_packets import digest
from prompt_calibration import calibrate
from cadence_blind import control
from chain_phases import solve
from chain_opportunity import V,KEY,D,OUT as PATHS
from protected_projection import operate,assign_prior,combine
from external_readout import OUT as OLD
from rotation_decomposition import save

OUT=BASE/'s513out'
PANELS=['als','matrix','geo']


def split(tag):
    d=pd.read_csv(D/'BNCI/panel.csv')
    v=d.loc[d.tag==tag].sort_values(['person','source','trial']).copy()
    v['ordinal']=v.groupby('person').cumcount()
    end=17 if tag=='als'else 12
    v['test']=v.ordinal>=end
    v['number']=v.ordinal-end
    legacy=pd.read_csv(OLD/(tag+'.csv'))
    a=legacy[legacy.model=='eeg']
    test=v[v.test]
    assert list(map(tuple,test[['person','number']].to_numpy()))==list(map(tuple,a[['person','number']].to_numpy()))
    assert (test['supported']==test.logged).all()
    return v


@lru_cache(None)
def target(file):
    with np.load(D/'BNCI/keys'/file)as z:
        y=z['mask'][:,int(z['cue'])].astype(bool)
        assert y.sum()*6==len(y)
        return y


def signals(file):
    with np.load(D/'BNCI/signals'/file)as s:
        x=s['recorded']
    with np.load(D/'BNCI/keys'/file)as b:
        pi=b['permutation'];t=b['tick']
    return x,t,pi


def train(records):
    x=[];y=[]
    for a in records.itertuples():
        X,t,pi=signals(a.file)
        x.append(X[:,4:,:].astype(float))
        y.append(target(a.file)[pi])
    X=np.vstack(x);Y=np.concatenate(y)
    Z=(X-X.mean(2,keepdims=True)).reshape(len(X),-1)
    w,err=calibrate(Z,Y)
    h=w.reshape(12,8)
    v=np.r_[np.zeros((4,8)),h-h.mean(1,keepdims=True)].ravel()
    np.testing.assert_allclose(X.reshape(len(X),-1)@v[32:],Z@w,atol=1.e-10)
    return v,err


def inference(w,z,paths,prior,aux,own):
    """No test time vector, marker mask, target, person, filename or prompt."""
    out={}
    for key,a in z.items():
        path=solve(a).path
        out[key+'_path']=path
        s=a.reshape(len(a),-1).astype(float)@w
        p=assign_prior(path,prior)
        out[key+'_wave']=s
        out[key+'_rank']=p
        out[key+'_joint']=combine(s,p)
        if key=='real':
            assert np.array_equal(path,paths)
            out['prior_personal']=assign_prior(path,own)
            out['prior_auxiliary']=assign_prior(path,aux)
    return out


def run_one(task):
    tag,p=task
    v=split(tag)
    train_records=v[(v.person==p)&~v.test]
    eval_records=v[(v.person==p)&v.test]
    donor=v[(v.person!=p)&v.test]
    assert not set(donor.file)&set(eval_records.file)
    w,error=train(train_records)
    prior=np.mean([target(q)for q in donor.file],0)
    own=np.mean([target(q)for q in train_records.file],0)
    aux={i:np.mean([target(q)for q in sub.file],0)for i,sub in donor.groupby('number')}
    data=pd.read_csv(KEY/'roster.csv')
    data=data[data.study==tag].set_index('record')
    uid=tag+'-'+str(p)
    pred=dict(w=w,prior=prior,own=own)
    inp={};audit=[]
    for r in eval_records.itertuples():
        x,t,pi=signals(r.file)
        row=data.loc['BNCI-'+r.file]
        f=f'{row.batch:04d}.npz'
        with np.load(V/f)as a:np.testing.assert_array_equal(x,a[str(row.key)])
        with np.load(PATHS/'calls'/f)as a:paths=a[f'{row.key}_recorded_path']
        altered,check=operate(x,w)
        rng=np.random.default_rng([513,p,r.number]+list(tag.encode()))
        white,ind=control(t,pi,r.rate,8,rng)
        blocks=dict(real=x,altered=altered,white=white,separate=ind)
        result=inference(w,blocks,paths,prior,aux[r.number],own)
        key=str(r.number)+'_'
        # The explicit comparator alone gets the ordered-rank index.
        result['visible_rank']=prior[pi]
        result['visible_joint']=combine(result['real_wave'],prior[pi])
        pred.update({key+k:a for k,a in result.items()})
        inp.update({key+k:a for k,a in blocks.items()})
        audit.append(dict(tag=tag,person=p,number=r.number,train_n=len(train_records),donors=donor.person.nunique(),
             card=len(x),person_fit_error=error,**check))
    save(OUT/'pred'/(uid+'.npz'),**pred)
    save(OUT/'signals'/(uid+'.npz'),**inp)
    return audit


def run():
    work=[(t,int(p))for t in PANELS for p in sorted(split(t).person.unique())]
    with ProcessPoolExecutor(3)as pool:r=pd.DataFrame([a for job in pool.map(run_one,work)for a in job])
    assert len(r)==264
    r.to_csv(OUT/'audit.csv',index=False)
    cols=list(r)[7:]
    tab(513,'preservation',r.groupby('tag')[cols].max().reset_index())
    seals=[dict(kind=k,**digest(list((OUT/k).glob('*.npz'))))for k in ['signals','pred']]
    tab(513,'seal',seals)
    print(len(r),r.card.sum(),r[cols].max().to_dict())


if __name__=='__main__':run()
