"""S242. Same-input competitors to the estimated benefit of central activity.
Held-out P, T, F, U, G, D, B and K are deterministic functions of the Q+A
raw features already extracted for S240. The pre-audio projection operator P
can learn relationships with the scalp in *training* data only.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from thapa_native import CH,CENTRAL,WINDOWS,indices,ROOT
from thapa_audit import trials
from thapa_history import streamed,SIGNS,corrected
from thapa_classify import features,lda,lag_indices
from choice_bets import ranks
from choice_logit import fit,logp,tie_score
from sensor_increment import folds,GRP,history,design,prepare,COMB

EXTRA='PMRLVTFUGK'
SPECS={'HQA':'HQA','HQAC':'HQAC','HQAP':'HQAP','split':'HQADBTFUG',
       'HQAM':'HQAM','HQAR':'HQAR','HQAV':'HQAV'}
SPECS.update({'J'+k:'HQADBTFUGP'+k for k in ['','C','R','L','V','K','KC']})
METHODS=list(SPECS)
FAMILY=[(k,'HQA')for k in ['HQAP','split','HQAM','HQAR','HQAV','J']]+[(k,'J')for k in ['JC','JR','JL','JV']]+[('JC','JK')]

def normalize(v):
    z=v-v.mean(-1,keepdims=True)
    n=np.linalg.norm(z,axis=-1,keepdims=True)
    return np.divide(z,n,out=np.zeros_like(z),where=n>0)

def spatial():
    m=np.zeros((2,len(CENTRAL)))
    for i,side in enumerate(['C3','C4']):
        neighbors=[['FC5','FC1','CP5','CP1'],['FC6','FC2','CP6','CP2']][i]
        m[i,CENTRAL.index(side)]=1
        m[i,indices(CENTRAL,neighbors)]=-.25
    return m

def regression(x,v):
    """One prespecified, fixed linear relation across time bins, without a label."""
    a=x.reshape(-1,x.shape[-1]);b=v.reshape(-1,v.shape[-1])
    rms=np.sqrt((a*a).mean(0));rms=np.where(rms>0,rms,1)
    return np.linalg.lstsq(a/rms,b,rcond=None)[0]/rms[:,None]

def first(u,f):
    x=f[u.native.to_numpy()];ch={g:indices(CH,GRP[g])for g in 'QAC'}
    q=x[:,:,ch['Q']];a=x[:,:,ch['A']];c=x[:,:,ch['C']]
    # Preserve the stored time mean order for deterministic extraction.
    qa=np.concatenate([q,a],axis=2)
    p=qa[...,:5].transpose(0,1,3,2)
    mu=c[...,:5].transpose(0,1,3,2)
    y=u.y.to_numpy(int)
    z=np.full((len(u),len(EXTRA),len(WINDOWS),4),np.nan);r=[];L=spatial()
    for tr,te in folds(u):
        v=regression(p[tr,0],mu[tr,0])
        same=np.r_[tr,te]
        pred=p[same]@v
        raw=mu[same];rem=raw-pred
        assert np.isfinite(pred).all()
        for t in range(len(WINDOWS)):
            val=dict(P=pred[:,t],M=raw[:,t],R=rem[:,t],L=rem[:,t]@L.T,V=c[same,t,:,-1],
                T=q[same,t,:,:5],F=a[same,t,:,:5],U=q[same,t,:,-1],G=a[same,t,:,-1],K=qa[same,t])
            for j,k in enumerate(EXTRA):
                b=val[k].reshape(len(same),-1)
                z[te,j,t]=lda(b[:len(tr)],y[tr],b[len(tr):])
            r.append(dict(person=u.person.iloc[te[0]],window=WINDOWS[t],split='learning' if u.day.iloc[te[0]]==1 else 'held',
                          n=len(te),raw=np.sum(raw[len(tr):,t]**2),residual=np.sum(rem[len(tr):,t]**2)))
    assert np.isfinite(z).all()
    return z,pd.DataFrame(r)

def calibrate(u,s,z):
    H=history(u)
    previous=np.full(len(u),-1);pairs=lag_indices(u);previous[pairs]=pairs-1
    y=u.y.to_numpy(int)
    scores=np.full((2,len(u),len(WINDOWS),len(METHODS),4),np.nan)
    rows=[];part=list(prepare(u,None))
    for t in range(len(WINDOWS)):
        d={'H':H}
        for j,k in enumerate(GRP):
            if k in 'QAC':d[k]=ranks(s[:,j,t])[...,None]
            if k in 'QA':d[{'Q':'D','A':'B'}[k]]=normalize(s[:,j,t])[...,None]
        for j,k in enumerate(EXTRA):d[k]=ranks(z[:,j,t])[...,None]
        for i,(name,parts)in enumerate(SPECS.items()):
            v=design(d,parts)
            for pid,tr,te in part:
                w,b=fit(v[tr],y[tr])
                rows.append(dict(name=name,person=pid,window=WINDOWS[t],gap=b,last_weight=w[-1]))
                scores[0,te,t,i]=logp(v[te],w)
                ix=te[previous[te]>=0]
                q=np.concatenate([H[ix],v[previous[ix],:,H.shape[-1]:]],axis=-1)
                scores[1,ix,t,i]=logp(q,w)
    return scores[:,u.day>1],pd.DataFrame(rows)

def separate(logq,y,sign):
    z=np.asarray(y,int)
    match=sign[z,None]==sign[None,:]
    true=np.take_along_axis(logq,z[:,None,None,None],axis=-1)[...,0]
    first=logsumexp(np.where(match[:,None,None,:],logq,-np.inf),axis=-1)
    # Direct normalization within the selected pair is a separate check.
    pair=np.array([np.flatnonzero(sign==k)for k in (-1,1)])[(sign[z]>0).astype(int)]
    conditional=logsumexp(np.take_along_axis(logq,pair[:,None,None,:],axis=-1),axis=-1)
    np.testing.assert_allclose(first,conditional,rtol=1e-13,atol=1e-12)
    within=true-conditional
    np.testing.assert_allclose(first+within,true,atol=5e-12)
    return first+np.log(2),within+np.log(2)

def assess(u,s):
    for name,i,mask in [('all',0,u.valid),('old',1,u.previous>=0),('adjacent',0,u.previous>=0),
                        ('automatic',0,u.manual.eq(0)),('nonoverlap',0,u.rt>=.5)]:
        for pid in u.person.unique():
            sel=(mask&(u.person==pid)).to_numpy()
            if not sel.any():continue
            a=s[i,sel];y=u.y.values[sel]
            np.testing.assert_allclose(np.exp(a).sum(-1),1,atol=1e-12)
            l=np.take_along_axis(a,y[:,None,None,None],axis=-1)[...,0]+np.log(4)
            stats=dict(nats=l.mean(0),accuracy=tie_score(a,y[:,None,None]).mean(0))
            for k,sign in zip(['side','height','water'],SIGNS.T):
                q,z=separate(a,y,sign)
                stats[k]=q.mean(0);stats['given_'+k]=z.mean(0)
            for j,m in enumerate(METHODS):
                for t,phase in enumerate(WINDOWS):
                    yield dict(subset=name,person=pid,n=sel.sum(),method=m,window=phase,
                        **{k:v[t,j] for k,v in stats.items()})

def main(base):
    out=ROOT/'results/S242';out.mkdir(exist_ok=True)
    pri=base/'s242';pri.mkdir(exist_ok=True)
    t,mu,p=trials(base,True)
    u=streamed(t)[0].reset_index(names='native')
    with np.load(base/'s240/sensors.npz')as a:
        np.testing.assert_equal(a['index'],u.native.values)
        np.testing.assert_equal(a['groups'],list(GRP));s=a['z']
    z,cv=first(u,features(mu,p))
    cv.to_csv(pri/'projection.csv',index=False)
    np.savez_compressed(pri/'extra.npz',index=u.native,extra=list(EXTRA),window=WINDOWS,z=z)
    a=cv.groupby(['window','split','person'])[['residual','raw']].sum().reset_index()
    a['r2']=1-a.residual/a.raw
    a.groupby(['split','window']).r2.agg(['size','median','mean','min','max']).to_csv(out/'r2.csv')
    scores,summary=calibrate(u,s,z)
    held=u[u.day>1]
    with np.load(base/'s240/predictions.npz')as v:
        np.testing.assert_equal(v['index'],held.native.values)
        for k in ['HQA','HQAC']:np.testing.assert_allclose(scores[:,:,:,METHODS.index(k)],v['logq'][:,:,:,COMB.index(k)],atol=1e-10)
    np.savez_compressed(pri/'forecasts.npz',index=held.native,methods=METHODS,window=WINDOWS,logq=scores)
    summary.to_csv(pri/'calibrate.csv',index=False)
    h=pd.DataFrame(assess(held,scores));h.to_csv(pri/'people.csv',index=False)
    r=h.groupby(['subset','window','method'])
    z=r[['accuracy','nats','side','given_side','height','given_height','water','given_water']].mean()
    z['people']=r.n.size();z['n']=r.n.sum();z.to_csv(out/'summary.csv')
    p=h[(h.subset=='all')&(h.window=='pre')].pivot(index='person',columns='method',values='nats')
    g=corrected({a+'-'+b:p[a]-p[b]for a,b in FAMILY});g.to_csv(out/'tests.csv',index=False)
    print(z.loc['all','pre'].round(5).to_string())
    print(g[['test','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
