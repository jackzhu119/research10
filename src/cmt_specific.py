"""S260. A factorial specificity test at fixed sites and frequencies.

Let X be the matrix of log power ratios at two bands and three sites.
If Y_ij = X_ij + a_i + b_j, all double differences are unchanged.
Conversely if double differences agree, Y-X equals
(Y-X)_{i0} + (Y-X)_{0j} - (Y-X)_{00}, proving maximality for the
entire interaction (two coordinates). The single planned left contrast
is one of two coordinates. This is not a source localization result.
"""
from pathlib import Path
import sys
import pandas as pd,numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax
from scipy.stats import rankdata
from cmt_profiles import context,get,duration,POWER,corrected,ROOT,residual
from open_dictionary import match_labels,tie_score
NAMES=['beta','beta_R','beta_F','high','high_R','high_F','grand','band','site_L','diff_L','diff_R','diff_F',
       'interaction','interaction_RF','left_right','left_front']
def feature(x):
    a=x.reshape(-1,2,3)
    grand=a.mean(axis=(1,2))
    delta=a[:,0]-a[:,1]
    site=a.mean(axis=1)
    double=delta[:,0]-delta[:,1:].mean(1)
    row=a.mean(axis=2)
    err=a-site[:,None]-row[:,:,None]+grand[:,None,None]
    np.testing.assert_allclose(double,3*err[:,0,0],atol=1e-11)
    return np.column_stack([x,grand,delta.mean(1),site[:,0]-site[:,1:].mean(1),delta,
                          double,delta[:,1]-delta[:,2],x[:,0]-x[:,1],x[:,0]-x[:,2]])
def observe(data,local=False,ref=True):
    s='_local'if local else ''
    w=['L'+s,'R'+s,'front']
    p=data[:,[POWER.index(k)for k in w+['hf_'+v for v in w]]]
    v=duration(p,0,800)
    if ref:v/=duration(p,-2500,-2200)
    if (v<=0).any():raise ValueError('zero in recorded data')
    return feature(10*np.log10(v))
def rank_correlate(x,y):
    z=np.column_stack((x,y))
    if len(z)<2:return np.full((x.shape[1],y.shape[1]),np.nan)
    a=rankdata(z,axis=0);a-=a.mean(0)
    c=np.linalg.norm(a,axis=0)
    a=np.divide(a,c,out=np.full_like(a,np.nan),where=c>0)
    return a[:,:x.shape[1]].T@a[:,x.shape[1]:]
def loss(z,d,y):
    w=z.reshape(d.shape[1],3)
    s=log_softmax(d@w,axis=1)
    p=np.exp(s);p[np.arange(len(y)),y]-=1
    reg=.5*np.sum(w[1:]**2)
    ll=-s[np.arange(len(y)),y].sum()+reg-.5*log_softmax(w[0]).sum()
    grad=d.T@p
    grad[0]+=.5*(3*np.exp(log_softmax(w[0]))-1)
    grad[1:]+=w[1:]
    return ll,grad.ravel()
def learn(x,y,q):
    mu=x.mean(0);sd=x.std(0);sd[sd==0]=1
    transform=lambda mat:np.column_stack([np.ones(len(mat)),(mat-mu)/sd])
    d=transform(x)
    result=minimize(loss,np.zeros(3*d.shape[1]),args=(d,y),jac=True,method='L-BFGS-B',
                 options=dict(ftol=1e-12,gtol=1e-8,maxiter=1000))
    if not result.success:raise ValueError(result.message)
    return transform(q)@result.x.reshape(d.shape[1],3)

def scores(q,f,peers):
    tr=(q.linked&(q.block<=4)).values
    he=q[q.block>=5].index.values
    z=q.z.values[he];ok=q.linked.values[he]
    shared=np.concatenate([match_labels(h.y.to_numpy(),peers,6,7)[0] for _,h in q.loc[he].groupby('block')])
    shared=shared.reshape(-1,2,3).sum(1)
    assert np.all(shared[np.arange(len(z)),z]>0)
    models={'null':[],'beta':[0],'high':[3],'difference':[9],'interaction':[12],'joint_interaction':[12,13],
        'high_all':[3,4,5],'other_five':[1,2,3,4,5],'all':list(range(6))}
    for name,j in models.items():
        logits=np.zeros((len(he),3))
        if j:logits[ok]=learn(f[tr][:,j],q.z.to_numpy()[tr],f[he[ok]][:,j])
        for mode,base in [('uniform',np.full(logits.shape,1/3)),('history',shared)]:
            b=np.log(base,out=np.full_like(base,-np.inf),where=base>0)
            p=log_softmax(logits+b,axis=1)
            assert np.all(np.exp(p)[base==0]==0)
            nats=p[np.arange(len(z)),z]-b[np.arange(len(z)),z]
            yield dict(method=name,prior=mode,n=len(z),linked=ok.sum(),acc=tie_score(p,z).mean(),
              nats=nats.mean(),valid_nats=nats[ok].mean(),overall_nats=np.mean(p[np.arange(len(z)),z])+np.log(3))
def prepare(base):
    d=context(base)
    v=d.y.to_numpy().reshape(34,9,42)
    frames=[];forecasts=[];cr=[]
    for pid,g in d.groupby('person'):
        q,x=get(base,pid,g)
        info=dict(person=pid,primary=q.primary.iloc[0],aligned=q.aligned.iloc[0])
        for name,loc,ref in [('main',False,True),('local',True,True),('post',False,False)]:
            f=observe(x,loc,ref)
            for m,case in [(name,q.linked)]+([('auto',q.linked&q.auto)]if name=='main' else []):
                h=q[case].copy()
                a=h[['person','block','trial','s','z','primary','aligned']].copy()
                a[NAMES]=f[h.index];a['view']=m;frames.append(a)
                u=h[h.native_valid_k&~h.native_mad]
                for k,group in [('cell',['y']),('status',['y','success'])]:
                    stats=[]
                    for _,r in u.groupby(group):
                        stats.append(rank_correlate(f[r.index],r[['native_pv','native_pa']].to_numpy()))
                    mat=np.stack(stats)
                    counts=np.isfinite(mat).sum(0)
                    avg=np.nanmean(mat,axis=0)
                    for i,metric in enumerate(NAMES):
                        for j,key in enumerate(['pv','pa']):
                            cr.append(dict(**info,view=m,type=k,metric=metric,measure=key,n=len(u),
                                defined=counts[i,j],cells=len(stats),r=avg[i,j]))
            if name=='main':
                donors=np.delete(v,pid-1,axis=0).reshape(-1,42)
                for row in scores(q,f,donors):forecasts.append(dict(**info,**row))
    return pd.concat(frames,ignore_index=True),pd.DataFrame(forecasts),pd.DataFrame(cr)

def infer(a,f,c,out):
    contrasts=[];assoc=[];models=[];reg=[];ch={}
    for subset in ['primary','all','independent_order','canonical']:
        def restrict(z):
            if subset=='all':return z
            t=z[z.primary]
            if subset=='primary':return t
            return t[t.aligned.eq(9 if subset=='canonical'else 0)]
        for k,h in restrict(a).groupby('view'):
            p=h.groupby(['person','z'])[NAMES].mean()
            b=p.xs(2,level=1)-p.xs(0,level=1)
            for key,t in b.items():
                if subset=='primary'and k=='main'and key in ['beta','high','diff_L','interaction']:ch[key]=t
                means=p[key].groupby('z').mean()
                contrasts.append(dict(subset=subset,view=k,metric=key,n=len(t),trials=len(h),slow=means[0],medium=means[1],
                        fast=means[2],estimate=t.mean(),median=t.median(),se=t.std()/np.sqrt(len(t)),
                        pos=(t>0).sum(),neg=(t<0).sum()))
            v=residual(np.column_stack([h.z.eq(1),h.z.eq(2),h.s,h[NAMES]]).astype(float),
                   [h.person.values,(h.block*42+h.trial).values])
            coef,_,_,vals=np.linalg.lstsq(v[:,:3],v[:,3:],rcond=None)
            rank=(vals>1.e-10).sum()
            for idx,key in enumerate(NAMES):reg.append(dict(subset=subset,view=k,metric=key,rank=rank,high=coef[1,idx]if rank==3 else np.nan))
        for (name,kind,k,j),h in restrict(c).groupby(['view','type','metric','measure']):
            u=h.set_index('person').r
            if subset=='primary'and name=='main'and kind=='cell'and k in ['beta','interaction']:ch[k+'_'+j]=u
            assoc.append(dict(subset=subset,view=name,type=kind,metric=k,measure=j,n=len(u),r=u.mean(),median=u.median(),
               se=u.std()/np.sqrt(len(u)),pos=(u>0).sum(),neg=(u<0).sum(),cells=h.cells.sum(),defined=h.defined.sum()))
        for mode,h in restrict(f).groupby('prior'):
            if subset=='primary':
                u=h.pivot(index='person',columns='method',values='nats')
                ch['add_beta_'+mode]=u['all']-u.other_five
            for m,g in h.groupby('method'):
                models.append(dict(subset=subset,prior=mode,method=m,people=len(g),n=g.n.sum(),linked=g.linked.sum(),
                    **g[['acc','nats','valid_nats','overall_nats']].mean().to_dict()))
    assert len(ch)==10
    t=corrected(ch);t.to_csv(out/'tests.csv',index=False)
    print(t[['test','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(6).to_string(index=False))
    for k,z in [('effects',contrasts),('rank',assoc),('prediction',models),('position',reg)]:
        h=pd.DataFrame(z);h.to_csv(out/(k+'.csv'),index=False)
        if k=='prediction':print(h[h.subset.eq('primary')].round(5).to_string(index=False))
        if k=='rank':print(h[h.subset.eq('primary')&h.view.eq('main')&h.type.eq('cell')&h.metric.isin(['beta','high','interaction'])].round(5).to_string(index=False))
def main(base):
    out=ROOT/'results/S260';out.mkdir(exist_ok=True)
    d=base/'s260';d.mkdir(exist_ok=True)
    a,f,c=prepare(base)
    for name,v in [('observed',a),('forecast',f),('rank',c)]:v.to_csv(d/(name+'.csv'),index=False)
    infer(a,f,c,out)
if __name__=='__main__':main(Path(sys.argv[1]))
