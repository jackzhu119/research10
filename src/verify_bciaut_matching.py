"""S559. Recompute all matched held scores and paired inference after sealing."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import sys
import numpy as np
import pandas as pd
from sklearn.covariance import oas
from first_order import ROOT,tab
from bciaut_matching import check
from bciaut_matched_fit import OUT,LOCK,FIXED,VIEWS,WAVES,setup,name,SEEDS,EPOCHS,network,stamp,JOBS,graphs
from verify_bciaut_blind import basis
from verify_pooled_epochs import physical
from bciaut_scores import MODES
from appliance_eeg import idx,interval
from script_transfer import adjust
from composition_scores import sign_test

PRIMARY=['oas','eegnet','contact','joint']


def original_stats(x,y):
    a=x[y].mean(0);b=x[~y].mean(0)
    centered=x-np.where(y[:,None],a,b)
    cov,_=oas(centered,assume_centered=True)
    return np.linalg.solve(cov,a-b)


def replay(q,state):
    import torch
    model=network(8,103)
    model.load_state_dict({k:torch.from_numpy(state[k])for k in model.state_dict()},strict=True)
    model.eval()
    with torch.inference_mode():
        # Different batch boundaries from the writer.
        outputs=torch.cat([model(s)for s in torch.from_numpy(q).split(64)]).numpy()
    score=outputs[:,1]-outputs[:,0]
    np.testing.assert_allclose(score,state['score'],rtol=2.e-5,atol=2.e-5)
    loss=state['curve']
    assert loss.shape==(EPOCHS,)and np.isfinite(loss).all()
    return np.max(np.abs(state['score']-score)),loss[0],loss[-1]


def credits(votes,obj):
    """Both training arms evaluated on both sets of exactly the same queries."""
    x=np.asarray(votes).reshape(2,len(obj),2,8)
    if not np.isfinite(x).all():raise ValueError('non-finite vote')
    target=(np.arange(8)==obj[:,:,None])
    true=x[:,target].reshape(2,len(obj),2,1)
    wrong=x[:,~target].reshape(2,len(obj),2,7)
    top=(wrong<=true).all(-1)/(1+(wrong==true).sum(-1))
    rank=((true>wrong)+.5*(true==wrong)).mean(-1)
    def assign(a):
        same=np.stack([a[0,:,0],a[1,:,1]],axis=1)
        other=np.stack([a[1,:,0],a[0,:,1]],axis=1)
        assert np.allclose(same.sum()+other.sum(),a.sum())
        return np.stack([same,other],axis=0)
    return assign(top),assign(rank)


def edge_counts(e,tr,test,y):
    keep=np.zeros(len(y),bool);keep[tr]=1
    i,j=e[:,:2].T
    left=np.r_[i,j];right=np.r_[j,i]
    yes=keep[left]
    number=np.bincount(right[yes],minlength=len(y))
    positive=np.bincount(right[yes&y[left]],minlength=len(y))
    return number[test],positive[test]>0


def read(job):
    p,v,pilot=job
    f=name(p,v)
    with np.load(LOCK/'plans'/f)as a:
        train=a['train'];query=a['test'];arm=a['arms'];labels=a['labels']
    meta=dict(person=p,visit=v)
    data,t,g=basis(f)
    gap=len(data[0]['y'])
    y=np.r_[data[0]['y'],data[1]['y']]
    item=np.r_[data[0]['flash'],data[1]['flash']]
    b=data[1]['object'];obj=b[arm]
    # Independently check chronological pair membership and disjoint rows.
    want=set()
    for target in range(8):
        h=np.flatnonzero(b==target)
        want.update(zip(h[::2],h[1::2]))
    assert want==set(map(tuple,np.sort(arm,axis=1)))
    assert np.all(obj[:,0]==obj[:,1])
    np.testing.assert_array_equal(y[query],obj[:,:,None]==np.arange(8))
    np.testing.assert_array_equal(item[query],np.broadcast_to(np.arange(8),query.shape))
    np.testing.assert_array_equal(g[query],np.broadcast_to(20+arm[:,:,None],query.shape))
    assert np.unique(query).size==query.size
    np.testing.assert_array_equal(item[train[0]],item[train[1]])
    np.testing.assert_array_equal(y[train],np.broadcast_to(labels,train.shape))
    assert np.array_equal(np.intersect1d(*train),np.arange(gap))
    assert not np.intersect1d(query,train).size
    held=query.ravel()
    declared=np.ones(len(y),bool);declared[held]=False
    for i,tr in enumerate(train):
        allowed=(g<20)|np.isin(g,arm[:,i]+20)
        np.testing.assert_array_equal(np.sort(tr),np.flatnonzero(allowed&declared))
    from_time=physical(t,353)
    table,part=graphs(f)
    graph=table['whole']['edges']
    with np.load(VIEWS/f)as a:x=np.concatenate([a['train_x'],a['test_x']])
    with np.load(FIXED/'scores'/f)as a:
        official=a['official'][:,0][held-gap]
        beta=a['official_beta'][0,0]
    votes={};safety=[];oa=[];direct=[];limited=[];net=[]
    with np.load(OUT/'linear'/f)as z:
        assert z['beta']==beta
        np.testing.assert_array_equal(official,z['official'])
        for side,tr in enumerate(train):
            w=original_stats(x[tr],y[tr])
            np.testing.assert_allclose(z[f'w{side}'],w,rtol=1.e-8,atol=1.e-8)
            base=z[f'oas{side}']
            oracle=x[held]@w
            np.testing.assert_allclose(base,oracle,rtol=1.e-8,atol=1.e-8)
            oa.append(base)
            real,positive=edge_counts(from_time,tr,query,y)
            a,h=edge_counts(graph,tr,query,y)
            _,s=edge_counts(graph[graph[:,2]<=196],tr,query,y)
            np.testing.assert_array_equal(h.ravel(),z[f'all{side}'])
            np.testing.assert_array_equal(s.ravel(),z[f'crop{side}'])
            assert np.sum(real[:,1-side])==0
            assert not h[:,1-side].any() and not s[:,1-side].any()
            safety.append(dict(**meta,arm=side,per_arm=len(tr),extra=len(tr)-gap,paired=len(arm),queries=query[:,side].size,
                   shared=real[:,side].sum(),other=real[:,1-side].sum(),exposed=np.sum(real[:,side]>0),
                   visible=np.sum(a[:,side]>0),raw_positive=positive[:,side].sum(),visible_positive=h[:,side].sum(),
                   pred_err=np.max(np.abs(oracle-base)),order_checks=len(tr),verified_test_rows=len(held)))
            direct.append(-h.ravel().astype(float));limited.append(-s.ravel().astype(float))
        votes.update(oas=np.stack(oa),contact=np.stack(direct),contact200=np.stack(limited))
        votes['joint']=official+beta*votes['contact']
        votes['joint200']=official+float(z['beta200'])*votes['contact200']
    with np.load(WAVES/f)as a:q=a['x'][held]
    replays=[]
    for seed in (SEEDS[:1]if pilot else SEEDS):
        current=[]
        for side in (0,1):
            with np.load(OUT/'neural'/f'{seed}-{side}'/f)as state:
                error,loss0,loss1=replay(q,state)
                current.append(state['score'].astype(float))
            replays.append(dict(**meta,seed=seed,side=side,tested=len(q),error=error,first=loss0,last=loss1))
        votes[f'seed{seed}']=np.stack(current)
        net.append(current)
    votes['eegnet']=np.mean(net,axis=0)
    results=[]
    for key,z in votes.items():
        top,auc=credits(z,obj)
        for metric,wins in [('object',top),('auc',auc)]:
            yes,no=wins
            if key.startswith('contact'):np.testing.assert_equal(no,.125 if metric=='object'else .5)
            results.append(dict(**meta,method=key,metric=metric,panels=yes.size,same=yes.mean(),other=no.mean(),
                 delta=(yes-no).mean(),gained=(yes>no).sum(),lost=(yes<no).sum()))
    return results,safety,replays


def summarize(d):
    effects=[];tests=[]
    for (m,h),g in d.groupby(['method','metric']):
        a=g.groupby('person')[['same','other','delta']].mean()
        I=idx(m,[0]*len(a),seed=559)
        x=a.delta.to_numpy()
        p,n,pv=sign_test(x)
        r=dict(model=m,metric=h,participants=len(a),visits=len(g),panels=g.panels.sum(),
             same=a.same.mean(),other=a.other.mean(),positive=p,negative=n,
             gained=g.gained.sum(),lost=g.lost.sum(),**interval(x,I))
        effects.append(r)
        if m in PRIMARY and h=='object':tests.append(dict(**r,p_raw=pv))
    tests=pd.DataFrame(tests)
    assert len(tests)==4
    tests['p_holm']=adjust(tests.p_raw)
    return pd.DataFrame(effects),tests


def run(pilot=False):
    if pilot:
        setup()
        records=[read((1,1,True))]
    else:
        check()
        assert pd.read_csv(ROOT/'results/S559/seal.csv').to_dict('records')==stamp('held')
        jobs=[(p,v,False)for p,v in JOBS if p!=1]
        with ProcessPoolExecutor(3,mp_context=get_context('spawn'),initializer=setup)as pool:
            records=list(pool.map(read,jobs))
    d,a,s=[pd.DataFrame([r for row in records for r in row[k]])for k in range(3)]
    forms,tests=summarize(d)
    if pilot:
        print('replay pass',len(s),s.tested.sum(),s.error.max(),len(a),a.pred_err.max())
        return
    assert len(s)==588 and len(a)==196
    d.to_csv(OUT/'visits.csv',index=False)
    a.to_csv(OUT/'safety.csv',index=False)
    s.to_csv(OUT/'replay.csv',index=False)
    support={k:int(a[k].sum())for k in ['per_arm','extra','paired','queries','shared','other','exposed','visible',
                        'raw_positive','visible_positive','order_checks','verified_test_rows']}
    tab(559,'verification',[dict(people=s.person.nunique(),visits=len(a)//2,linear=len(a),neural=len(s),
          max_linear=a.pred_err.max(),max_neural=s.error.max(),network_logits=s.tested.sum(),**support)])
    tab(559,'effects',forms);tab(559,'tests',tests)
    print(tests[['model','participants','panels','same','other','estimate','ci025','ci975','p_holm']].round(7).to_string(index=False))


if __name__=='__main__':run('pilot'in sys.argv)
