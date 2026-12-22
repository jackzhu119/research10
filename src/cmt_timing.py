"""S256. Compare Go- and contact-locked profiles on an identical trial set."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from scipy.sparse import csr_matrix,hstack
from cmt_profiles import context,get,select,around,db,duration,POWER,GRID,corrected,ROOT
NAMES=['L','L_local','L_native','R','front','hf_L']
TIME=np.arange(0,801,5)
GG=np.arange(-100,901,5)
CG=np.arange(-300,701,5)

def weights(b):
    """Equal weight for each available block, then uniform within block."""
    k,j,c=np.unique(b,return_inverse=True,return_counts=True)
    return 1./(len(k)*c[j])
def at(x,t):
    """x (N,R,J), requested time (N,M), linear interpolation on real data."""
    k=(t-GRID[0])/5.
    if k.min()<0 or k.max()>len(GRID)-1:raise ValueError('support')
    i=np.minimum(np.floor(k).astype(int),len(GRID)-2)
    d=k-i
    return (1.-d[:,None])*np.take_along_axis(x,i[:,None],2)+d[:,None]*np.take_along_axis(x,(i+1)[:,None],2)
def primitive(x):
    return np.concatenate([np.zeros((*x.shape[:-1],1)),(2.5*(x[...,1:]+x[...,:-1])).cumsum(-1)],-1)
def integral(x,c,t):
    """Evaluate the exact primitive of the piecewise-linear interpolant."""
    j=(t-GRID[0])/5
    if j.min()<0 or j.max()>len(GRID)-1:raise ValueError('support')
    i=np.minimum(j.astype(int),len(GRID)-2)
    u=(j-i)[:,None]
    take=lambda v,k:np.take_along_axis(v,k[:,None],2)
    return take(c,i)+(5*u-2.5*u*u)*take(x,i)+2.5*u*u*take(x,i+1)
def shift(x,a):
    """For pair i,j use response at its measured time i translated to endpoint j."""
    c=primitive(x)
    delta=a[:,None]-a[None,:]
    h=(integral(x,c,delta+800)-integral(x,c,delta))/800.
    g=duration(x,0,800)
    np.testing.assert_allclose(np.diagonal(h,axis1=0,axis2=2).T,g,atol=1e-10,rtol=1e-8)
    contact=(integral(x,c,a[:,None]+600)-integral(x,c,a[:,None]-200))[...,0]/800
    return h,g,contact
def distribution(block,mask):
    v=np.zeros(len(block));v[mask]=weights(block[mask]);return v
def crossed(pair,area,block,z):
    v=np.stack([distribution(block,z==s)for s in [0,2]])
    # H[a,b] averages curves drawn from a and evaluation times drawn from b.
    H=np.einsum('ai,irj,bj->abr',v,pair,v,optimize=True)
    mean=v@area
    time=(H[:,1]-H[:,0]).mean(0);shape=(H[1]-H[0]).mean(0)
    observed=mean[1]-mean[0]
    cov=(mean[1]-H[1,1])-(mean[0]-H[0,0])
    check=np.abs(observed-time-shape-cov)
    if np.max(check)>1.e-9:raise ArithmeticError
    return dict(observed=observed,timing=time,shape=shape,covariance=cov,
                slow_slow=H[0,0],slow_fast=H[0,1],fast_slow=H[1,0],fast_fast=H[1,1],error=check)
def basis(t,start,end):
    """Sparse linear hat basis at multiples of 80 ms. No regularization."""
    a=(np.asarray(t).ravel()-start)/80.
    n=(end-start)//80+1
    i=np.clip(a.astype(int),0,n-2)
    d=np.clip(a-i,0,1)
    cols=np.column_stack([i,i+1]).ravel()
    val=np.column_stack([1.-d,d]).ravel()
    return csr_matrix((val,cols,np.arange(0,2*len(a)+1,2)),shape=(len(a),n))
def predict(x,t,b):
    n,r,_=x.shape
    go=x[:,:,(TIME-GRID[0])//5].transpose(0,2,1)
    trial_t=np.broadcast_to(TIME,(n,len(TIME)))
    rel=trial_t-t[:,None]
    tk=np.ones(len(TIME));tk[[0,-1]]=.5;tk/=tk.sum()
    out=[];coverage=[]
    for f in [0,1]:
        train=b%2==f;test=~train
        lo=int(80*np.floor(rel[train].min()/80));hi=int(80*np.ceil(rel[train].max()/80))
        g=basis(trial_t,0,800);a=basis(rel,lo,hi)
        vis=(rel[test]<lo)|(rel[test]>hi)
        coverage.append(vis.sum()/vis.size)
        y=go.reshape(-1,r)
        fit=(distribution(b,train)[:,None]*tk).ravel()
        eva=(distribution(b,test)[:,None]*tk).ravel()
        res=[]
        for h in [g,a,hstack([g,a],format='csr')]:
            hw=h.multiply(fit[:,None]).tocsr()
            gram=(hw.T@h).toarray()
            beta=np.linalg.pinv(gram,hermitian=True)@(hw.T@y)
            e=(h@beta-y)**2
            res.append(eva@e)
        out.append(res)
    g,a,j=np.mean(out,axis=0)
    return dict(go_mse=g,contact_mse=a,joint_mse=j,improve=1.-j/g,
             contact_improve=1.-a/g,clamped=np.mean(coverage))
def aggregate(x,w,median=False):
    if not median:return np.einsum('i,ijk->jk',w,x,optimize=True)
    idx=np.argsort(x,axis=0)
    vw=w[idx].cumsum(axis=0)
    loc=np.argmax(vw>=.5,axis=0)
    pick=np.take_along_axis(idx,loc[None],axis=0)
    return np.take_along_axis(x,pick,axis=0)[0]
def heldpeak(x,grid,bounds,block,z,median):
    # Row averages are the same at each time even for irregular endpoints.
    rows=[]
    for f in [0,1]:
        w=distribution(block,z&(block%2==f))
        rows.append(aggregate(x,w,median))
    result=[]
    for f in [0,1]:
        k=select(rows[f],bounds,grid=grid)
        result.append((db(around(rows[1-f],k),1.),grid[k]))
    return np.mean(result,axis=0)
def analyze(x,b,z,t):
    v=weights(b)
    base=v@duration(x,-2500,-2200)
    x=x/base[None,:,None]
    g=x[:,:,(GG-GRID[0])//5]
    c=at(x,t[:,None]+CG[None])
    h,go,contact=shift(x,t)
    parts=crossed(h,go,b,z)
    models=predict(x,t,b)
    rows=[]
    for i in [0,1,2]:
        s=(z==i)
        data=dict(n=s.sum(),blocks=len(np.unique(b[s])),duration=weights(b[s])@t[s])
        for med,key in [(False,''),(True,'median_')]:
            data[key+'go_peak'],data[key+'go_time']=heldpeak(g,GG,(0,800),b,s,med)
            data[key+'contact_peak'],data[key+'contact_time']=heldpeak(c,CG,(-200,600),b,s,med)
        pred=[];obs=[];con=[]
        for f in [0,1]:
            train=(b%2==f)
            fit=distribution(b,train);test=distribution(b,(~train)&s)
            pred.append(np.einsum('i,irj,j->r',fit,h,test,optimize=True))
            obs.append(test@go);con.append(test@contact)
        data.update(go=np.mean(obs,0),contact=np.mean(con,0),predicted=np.mean(pred,0))
        data['residual']=data['go']-data['predicted']
        data['peak_diff']=data['go_peak']-data['contact_peak']
        data['median_diff']=data['median_go_peak']-data['median_contact_peak']
        data['go_db']=db(data['go'],1.);data['contact_db']=db(data['contact'],1.)
        rows.append(data)
    return rows,dict(**models,**parts)
def worker(args):
    base,pid,k=args
    q,x=get(base,pid,k)
    foo=[];bar=[]
    for name,mask in [('successful',q.linked&q.success.eq(1)),('endpoint',q.linked),('automatic',q.linked&q.auto&q.success.eq(1))]:
        d=q[mask]
        meta=dict(person=pid,primary=q.primary.iloc[0],cohort=name,roi=NAMES)
        v=x[d.index][:,[POWER.index(key)for key in NAMES]]
        if (v.shape[0]==0 or len(d.groupby(['z',d.block%2]))<6):raise ValueError
        rows,joint=analyze(v,d.block.values,d.z.values,d.endpoint.values)
        for i,m in enumerate(rows):foo.append(pd.DataFrame(dict(**meta,speed=i,**m)))
        bar.append(pd.DataFrame(dict(**meta,**joint)))
    return pd.concat(foo,ignore_index=True),pd.concat(bar,ignore_index=True)
def main(base):
    out=ROOT/'results/S256';out.mkdir(exist_ok=True)
    folder=base/'s256';folder.mkdir(exist_ok=True)
    d=context(base)
    with ProcessPoolExecutor(3)as pool:
        v=pool.map(worker,[(base,pid,g)for pid,g in d.groupby('person')])
        r,a=[pd.concat(q,ignore_index=True)for q in zip(*v)]
    r.to_csv(folder/'profiles.csv',index=False);a.to_csv(folder/'decompose.csv',index=False)
    effects=[];controls=[];ch={}
    for primary in [True,False]:
        x=r[r.primary]if primary else r
        y=a[a.primary]if primary else a
        for (cohort,roi),m in x.groupby(['cohort','roi']):
            k=(y.cohort==cohort)&(y.roi==roi)
            z=y[k].set_index('person').sort_index()
            info=dict(subset='primary' if primary else 'all',cohort=cohort,roi=roi,n=len(z),trials=m.n.sum())
            main=primary and cohort=='successful' and roi=='L'
            for name in ['duration','go_peak','contact_peak','peak_diff','go','contact','predicted','residual','go_db','contact_db',
                         'go_time','contact_time','median_go_peak','median_contact_peak','median_diff']:
                q=m.pivot(index='person',columns='speed',values=name)
                v=q[2]-q[0]
                if main and name in ['go_peak','contact_peak','peak_diff','go','contact','predicted','residual']:ch[name]=v
                effects.append(dict(**info,metric=name,slow=q[0].mean(),medium=q[1].mean(),fast=q[2].mean(),
                   estimate=v.mean(),median=v.median(),se=v.std()/np.sqrt(len(v)),pos=(v>0).sum(),neg=(v<0).sum()))
            if main:ch['improve']=z.improve
            for name in ['observed','timing','shape','covariance','error','improve','contact_improve','go_mse','contact_mse','joint_mse','clamped']:
                v=z[name]
                controls.append(dict(**info,component=name,estimate=v.mean(),median=v.median(),se=v.std()/np.sqrt(len(v)),
                        pos=(v>0).sum(),neg=(v<0).sum(),min=v.min(),max=v.max()))
    assert len(ch)==8
    t=corrected(ch);t.to_csv(out/'tests.csv',index=False)
    print(t[['test','estimate','lo','hi','median','positive','negative','holm_p','holm_sign_p']].round(6).to_string(index=False))
    for key,data in [('effects',effects),('decomposition',controls)]:
        v=pd.DataFrame(data);v.to_csv(out/(key+'.csv'),index=False)
        print(v[(v.subset=='primary')&(v.cohort=='successful')&(v.roi=='L')].iloc[:,5:].round(6).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
