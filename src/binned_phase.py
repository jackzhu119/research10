"""S491. Direct port of the existing S379 coarse solver; no raw signal to the matcher."""
import sys,hashlib
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from blind_bags import panel,name,STORE
from brainform_raw import F,data,K
from epoch_reassembly import approximate
from whole_run_views import DEST
from whole_run_inference import OUT as PRED
from bin_control import fixed_map,project
from periodic_order import apply_word
from periodic_scores import score,percycle
from appliance_eeg import idx,interval
from first_order import BASE,tab
from rotation_decomposition import save

OUT=BASE/'s491out'


def orthogonal(w):
    w=np.asarray(w,float)
    if w.ndim!=1 or len(w)<2 or not np.isfinite(w).all()or not np.linalg.norm(w)>0:
        raise ValueError('nonzero direction')
    d=len(w)
    rng=np.random.default_rng(491)
    v=w/np.linalg.norm(w)
    v[0]+=1. if v[0]>=0 else -1.
    P=np.eye(d)-2*np.outer(v,v)/(v@v)
    Q=np.eye(d)
    Q[1:,1:]=np.linalg.qr(rng.normal(size=(d-1,d-1)))[0]
    R=P@Q@P
    np.testing.assert_allclose(R.T@R,np.eye(d),atol=1.e-11,rtol=0)
    np.testing.assert_allclose(R@w,w,atol=1.e-10,rtol=1.e-12)
    return R


def partners(a):
    """Recompute S379's assignment strictly for auditing paths that contain cycles."""
    n,h,d=a.shape
    C=np.zeros((n+1,n+1))
    scores=[]
    for k in range(1,5):
        def center(x):
            return (x-x.mean(1,keepdims=True)).reshape(n,-1)
        A=center(a[:,k:]);B=center(a[:,:-k])
        dn=np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(B,axis=1))
        scores.append(np.divide(A@B.T,dn,out=np.full_like(dn,-1.),where=dn>0))
    C[:n,:n]=np.maximum.reduce(scores)
    np.fill_diagonal(C,-np.inf)
    i,j=linear_sum_assignment(C,maximize=True)
    assert np.array_equal(i,np.arange(n+1))
    return j


def call(X,word):
    # No trigger or physical time in this call. Code in epoch_reassembly.py
    # was developed on Lee and is imported without modification.
    a=np.asarray(X,dtype=float).reshape(len(X),12,-1)
    origin,route=approximate(a,range(1,5))
    n=len(X)
    links=np.full(n,n,int)
    if route is None:
        j=partners(a)
        if j[-1]!=origin:raise ValueError('assignment audit')
        links[:]=j[:-1]
    else:
        links[route[:-1]]=route[1:]
    return origin,route,links,apply_word(route,word,n)


def solve(r):
    key=name(r)
    target=OUT/'blind'/(key+'.npz')
    if target.is_file():return key
    x,q,_,_=fixed_map(250)
    with np.load(F/r.archive/('%03d.npz'%r.idx))as d:
        X=d['X'];t=d['t']
    with np.load(STORE/'blind'/(key+'.npz'))as z:w=z['word']
    rng=np.random.default_rng([491]+list(key.encode()))
    ii=t[:,None]+np.arange(x[0],x[-1])
    raw=project(X[ii],q,True)[0]
    g=project(rng.normal(size=X.shape)[ii],q,True)[0]
    h=project(rng.normal(size=(len(t),q[-1],8)),q,True)[0]
    states=dict(raw=raw,gaussian=g,independent=h)
    outputs={}
    if r.tag=='primary':
        with np.load(DEST/K/(r.source+'.npz'))as z:e=z['post'].astype(float)
        with np.load(PRED/K/(r.source+'.npz'))as z:erp=z['erp'];b=z['erp_w']
        np.testing.assert_allclose(e@b,erp,atol=1.e-11,rtol=1.e-12)
        u=e@orthogonal(b)
        gram=np.max(np.abs(e@e.T-u@u.T));err=np.max(np.abs(u@b-erp))
        assert gram<1.e-9 and err<1.e-9
        states.update(release=e,rotated=u)
        outputs.update(max_gram_difference=np.asarray(gram),max_score_difference=np.asarray(err))
    for label,features in states.items():
        shuffle=rng.permutation(len(t))
        i,route,adj,v=call(features[shuffle],w)
        restored=np.r_[shuffle,len(t)][adj][shuffle.argsort()]
        for response,val in dict(vote=v[shuffle.argsort()],first=shuffle[i],adjacent=restored,
                          route=shuffle[route]if route is not None else np.full(len(t),-1,int)).items():
            outputs[label+'_'+response]=np.asarray(val)
    save(target,**outputs)
    return key


def predict():
    q,r=panel()
    allrows=[SimpleNamespace(**a._asdict())for a in pd.concat([q,r]).itertuples()]
    with ProcessPoolExecutor(3)as p:
        keys=sorted(p.map(solve,allrows))
    assert len(set(keys))==len(keys)
    h=hashlib.sha256()
    for key in keys:
        with (OUT/'blind'/(key+'.npz')).open('rb')as f:h.update(hashlib.file_digest(f,'sha256').digest())
    tab(491,'prediction',[dict(files=len(keys),digest=h.hexdigest())])
    print('predicted',len(keys),h.hexdigest())


def report():
    q,r=panel()
    rows=[];qa=[]
    for a in pd.concat([q,r]).itertuples():
        y=data(a)['trigger'][:,2]==1
        with np.load(OUT/'blind'/(name(a)+'.npz'))as z:
            if a.tag=='primary':qa.append([z['max_gram_difference'].item(),z['max_score_difference'].item()])
            for k in [s[:-5]for s in z.files if s.endswith('_vote')]:
                pred=z[k+'_vote'];order=z[k+'_route'];adj=z[k+'_adjacent']
                credit=percycle(pred,y)
                rows.append(dict(tag=a.tag,unit=a.unit,record=name(a),method=k,
                    complete=int(order[0]>=0),right_order=int(np.array_equal(order,np.arange(len(y)))),
                    first=int(z[k+'_first']==0),perfect=int(np.array_equal(pred,y)),
                    adjacency=int(np.sum(adj[:-1]==np.arange(1,len(y))))/(len(y)-1),
                    usable_cycles=int(np.isfinite(credit).sum()),cycle_hits=float(np.nansum(credit)),
                    **score(pred,y)))
    r=pd.DataFrame(rows)
    r.to_csv(OUT/'measures.csv.gz',index=False)
    out=[]
    for (tag,method),a in r.groupby(['tag','method']):
        b=a.groupby('unit')[['auc','cycle','adjacency']].mean()
        meta=dict(source=tag,method=method,streams=len(a),ids=len(b),
                  first=a['first'].sum(),complete=a.complete.sum(),order=a.right_order.sum(),perfect=a.perfect.sum(),
                  eligible_cycles=a.usable_cycles.sum(),credit=a.cycle_hits.sum())
        for k in b:
            x=b[k].dropna().to_numpy();I=idx(tag,[0]*len(x),seed=491)
            out.append(dict(**meta,metric=k,units_scored=len(x),**interval(x,I)))
    tab(491,'scores',out)
    gram,logit=np.max(qa,axis=0)
    tab(491,'check',[dict(streams=len(qa),max_gram_error=gram,max_erp_error=logit)])
    print(pd.DataFrame(out).query("metric=='cycle'")[['source','method','streams','complete','order',
          'perfect','first','credit','eligible_cycles','estimate']].to_string(index=False))


if __name__=='__main__':
    if 'predict'in sys.argv:predict()
    if 'report'in sys.argv:report()
