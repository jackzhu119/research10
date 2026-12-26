"""S437. Post hoc input-unit invariance. No target-corpus fitted normalization."""
import numpy as np
import pandas as pd
from first_order import BASE,tab
from appliance_eeg import hit,idx,interval
from learn_composition import fit,weights,FEATURES,load,KEY,POLICY
from size_transfer import HOME,records,AX
from size_estimands import rescore,TAGS
from composition_scores import sign_test
from rotation_decomposition import save

OUT=BASE/'s437out'


def normalized(x):
    z=x.astype(float)
    z-=z.mean(1,keepdims=True)
    y=z[:,:,:96]
    scale=np.sqrt((y*y).mean(axis=(1,2),keepdims=True))
    z[:,:,:96]=np.divide(y,scale,out=np.zeros_like(y),where=scale>0)
    return z


def train(tag,d,x):
    z=normalized(x)
    scale=np.sqrt((z*z).mean((0,1)))
    assert np.all(scale>0)
    z/=scale
    params=dict(scale=scale)
    for policy,alpha in POLICY.items():
        w=weights(d,alpha)
        for method,k in FEATURES.items():
            h,steps,err=fit(np.ascontiguousarray(z[:,:,k]),d.y.to_numpy(),w)
            params[policy+'_'+method]=h
            if method=='interactions':
                ref=(BASE/'s432out/held.npz' if tag=='global' else BASE/'s428out'/('local-'+tag+'.npz'))
                with np.load(ref)as a:np.testing.assert_allclose(h,a[policy+'_'+method],atol=1.e-7)
    save(OUT/(tag+'.npz'),**params)
    return params


def evaluate(z,params):
    x=normalized(z)/params['scale']
    return {t+'_'+m:x[:,:,j]@params[t+'_'+m]for t in POLICY for m,j in FEATURES.items()}


def transfer(groups):
    frames=[];X=[];scores=[];checks=[]
    for g in groups:
        d,feat=load(g)
        q=(d.test==0)&d.supported
        frames.append(d[q]);X.append(feat[q])
        for tag in sorted(d.tag.unique()):
            tr=(d.tag==tag)&q
            te=(d.tag==tag)&(d.test==1)
            par=train(tag,d[tr].reset_index(drop=True),feat[tr])
            P=evaluate(feat[te],par)
            u=d.loc[te,KEY+['F','supported','y']].copy()
            for key,z in P.items():u[key]=hit(z,u.y.to_numpy())
            scores.append(u)
            print('local',tag,len(u),flush=True)
    p=train('global',pd.concat(frames,ignore_index=True),np.concatenate(X))
    del X
    with np.load(HOME/'signals.npz')as a:
        U=a['X'];noise=a['noise']
    d=records(8)
    te=d.test==1
    vals={}
    for k,sel in AX.items():
        Z=U[te,sel]
        h=evaluate(Z,p)
        # Every choice may have a different sensor unit. Coupled features are
        # dimensionless by construction. Check zeros with a separate unit test.
        z=Z.astype(float)
        multiplier=np.logspace(-6,6,len(z))
        z[:,:,:96]*=multiplier[:,None,None]
        alt=evaluate(z,p)
        for key,s in h.items():
            vals['held_%d_'%k+key]=s
            checks.append(dict(k=k,key=key,score_error=np.max(abs(alt[key]-s)),
                      changed=int(((alt[key].argmax(1))!=(s.argmax(1))).sum())))
        for t in POLICY:
            w=p[t+'_joint'][96:]
            R=normalized(Z)[:,:,96:132]/p['scale'][96:132]
            N=noise[:,:,sel].astype(float)
            N-=N.mean(2,keepdims=True);N/=p['scale'][96:132]
            for name,b in [('real',R),('clock',N[:,0]),('disjoint',N[:,1]),
                      ('back',np.roll(R,18,2)),('reverse_clock',np.roll(N[:,0],18,2))]:
                vals['held_%d_%s_only_%s'%(k,t,name)]=b@w
    assert max(r['score_error']for r in checks)<1e-7 and sum(r['changed']for r in checks)==0
    tab(437,'invariance',checks)
    save(OUT/'held_scores.npz',**vals)
    y,c,m=rescore(vals,d[te],'held')
    tab(437,'channels',m)
    y.to_csv(OUT/'held.csv',index=False)
    pd.concat(scores,ignore_index=True).to_csv(OUT/'local.csv',index=False)


def report():
    values=[];effects=[]
    def add(tag,k,level,test,z,keys):
        h=z.groupby(level='person').mean()
        meta=dict(group=tag,k=k,level=level,test=test,people=len(h),units=len(z))
        ii=idx(tag,[tag]*len(h),seed=437)
        for (t,m),x in keys.items():
            values.append(dict(**meta,training=t,method=m,**interval(h[x].to_numpy(),ii)))
        for m in ('joint','negative','interactions'):
            dif={t:h[keys[t,m]]-h[keys[t,'erp']]for t in POLICY}
            dif['contrast']=dif['half']-dif['uniform']
            for t,a in dif.items():
                v=a.to_numpy();p,n,b=sign_test(v)
                effects.append(dict(**meta,training=t,method=m,pos=p,neg=n,p=b,**interval(v,ii)))
    d=pd.read_csv(OUT/'local.csv',dtype={'person':str})
    keys={(t,m):t+'_'+m for t in POLICY for m in FEATURES}
    for tag,q in d.groupby('tag'):
        g=q[q.supported].groupby(KEY+['F'])[list(keys.values())].mean()
        F=g.xs(True,level='F');N=g.xs(False,level='F')
        for name,x in [('uniform',N+(F-N)/6),('half',(F+N)*.5),('shift',(F-N)/3),
                       ('native',q.groupby(KEY)[list(keys.values())].mean())]:
            add(tag,6,'partition',name,x,keys)
    h=pd.read_csv(OUT/'held.csv',dtype={'person':str})
    keys={k:'m%d'%j for j,k in enumerate(TAGS)}
    for level,q in h.groupby('level'):
        g=q.groupby(['person','command','test'])[list(keys.values())].mean()
        K=72 if level!='partition'else 0
        for policy,a in g.groupby(level='test'):add('A_RC',K,level,policy,a.droplevel('test'),keys)
        if 'half'in q.test.to_list():add('A_RC',K,level,'shift',g.xs('half',level='test')-g.xs('uniform',level='test'),keys)
    tab(437,'readouts',values);tab(437,'effects',effects)
    print(pd.DataFrame(effects).query("method=='joint' and test=='shift' and training=='contrast'").round(5).to_string(index=False))
    print(pd.DataFrame(effects).query("method=='joint' and training=='half'").pivot(
          index=['group','level'],columns='test',values='estimate').round(4).to_string())


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    transfer(['EP','SP','L'])
    report()
