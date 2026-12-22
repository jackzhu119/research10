"""S274. Freeze two categorical sensors per signal group on early blocks."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from sklearn.covariance import oas
from kinematic_pre import sensor,SENSORS
from kinematic_design import DUR,ROOT

def windows(event,key):
    """500 ms differences. Native [-500,2000) ms around PREVIOUS outward only."""
    if event.ndim!=3 or event.shape[1:]!=(90,71):raise ValueError
    a=sensor(event[:,10:60],key)
    if not np.isfinite(a).all():raise ValueError
    s=a.reshape(len(a),5,10,-1).mean(2)
    h=s[:,1:]-s[:,:1]
    return np.linalg.norm(np.concatenate([h,np.diff(h,axis=1)],axis=1),axis=-1),h.reshape(len(h),-1)

def vote(train,y,test,k=4):
    """OAS common within-category covariance. Deterministic first tie."""
    if len(y)!=len(train) or (np.bincount(y,minlength=k)==0).any():raise ValueError
    c=np.stack([train[y==j].mean(0)for j in range(k)])
    r=train-c[y]
    a,s=oas(r,assume_centered=True)
    if not np.any(a):return np.zeros(len(test),dtype=int)
    w=np.linalg.solve(a,c.T)
    h=test@w-.5*(c*w.T).sum(1)
    if not np.isfinite(h).all():raise ArithmeticError
    return np.argmax(h,axis=1)

def calibrate(train,y,fold,test):
    """No test label or fold enters this API."""
    r=np.empty(len(y),int)
    for k in np.unique(fold):
        f=fold==k
        r[f]=vote(train[~f],y[~f],train[f])
    count=np.zeros((4,4),int)
    np.add.at(count,(y,r),1)
    ch=(count+.5)/(count.sum(1)[:,None]+2.)
    return ch,vote(train,y,test),r,count

def read(base,pid,t,u):
    take=t.inward==0
    w=t[take].reset_index(drop=True);z=u[take].reset_index(drop=True)
    assert ((w.cue==z.cue)&(w.dir==z.dir)).all() and len(w)==480
    assert np.all(w.block.to_numpy()==np.arange(480)//48)
    assert np.all(w.slot.to_numpy()==np.arange(480)%16)
    m=int((w.cue.shift(-1)-w.cue).min())
    n=int((z.start_all.shift(-1)-w.cue).min())
    assert min(m,n)>1000
    with np.load(base/f's270/p{pid:03}.npz')as f:
        event=f['event_trace'][take.values]
        b=f['bounds']
    assert ((w.cue-250>=b[w.block])&(w.cue+1000<=b[w.block+1])).all()
    q=np.array([list(DUR).index(x)for x in w.condition]);d=w.dir.to_numpy()-1
    # Ordering Q major, D minor. Verify only, not used to fit on test data.
    y=(4*q+d).reshape(10,3,16)
    assert np.all(y==y[:,:1]) and np.all(np.sort(y,-1)==np.arange(16))
    f=w.block.to_numpy()[:240];items=[]
    for key in SENSORS:
        rows=[]
        for x,v in zip(windows(event,key),[q,d]):
            a,h,r,c=calibrate(x[:240],v[:240],f,x[240:])
            rows.append((a,h,r,c))
        items.append(rows)
    return dict(channels=np.array([[k[0]for k in g]for g in items]),
                held=np.array([[k[1]for k in g]for g in items]),
                early=np.array([[k[2]for k in g]for g in items]),
                count=np.array([[k[3]for k in g]for g in items]),
                labels=np.stack([q,d]),gaps=np.array([m,n],int))

def main(base):
    d=base/'s274';d.mkdir(exist_ok=True)
    t=pd.read_csv(base/'s268/legs.csv');u=pd.read_csv(base/'s270check/links.csv')
    rows=[read(base,pid,t[t.person==pid],u[u.person==pid])for pid in range(1,21)]
    r={k:np.stack([z[k]for z in rows])for k in rows[0]}
    np.savez_compressed(d/'votes.npz',sensors=SENSORS,**r)
    with np.load(d/'votes.npz')as f:
        for k,v in r.items():np.testing.assert_array_equal(v,f[k])
    assert (r['count'].sum(-1)==60).all()
    print('calibration and sealed inputs',r['held'].shape,'min gaps (samples from window end)',r['gaps'].min(0)-1000)

if __name__=='__main__':main(Path(sys.argv[1]))
