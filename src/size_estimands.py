"""S432. Cross-size evaluation of single partition and intact 72-item decisions."""
from itertools import combinations,product
import numpy as np
import pandas as pd
from scipy.special import logsumexp,softmax
from first_order import tab
from appliance_eeg import idx,interval,hit
from composition_scores import sign_test
from size_transfer import OUT,HOME,records,AX
from axis_composition import one_axis,support

MODELS=['erp','joint','negative','interactions']
TAGS=list(product(('uniform','half'),MODELS))


def joint_prob(c,half):
    # Exact integer coordinates relative to [3/8,3/9] or [3/2,3/2].
    shift=np.array([36,36]if half else [9,8])
    U,r,n=np.unique(24*c-shift,return_counts=True,return_inverse=True,axis=0)
    valid=support(tuple(map(tuple,U.tolist())))
    if not valid.any():return
    z=U[valid].astype(float)/24
    p=np.log(n[valid])
    _,s,V=np.linalg.svd(z,full_matrices=False)
    a=z@V[s>max(z.shape)*np.finfo(float).eps*max(s,default=0)].T
    x=np.zeros(a.shape[1])
    for it in range(100):
        h=p+a@x
        w=softmax(h);g=w@a
        if np.linalg.norm(g)<1e-11:break
        H=(a.T*w)@a-np.outer(g,g)
        v=np.linalg.solve(H,g)
        step=1
        while logsumexp(h-a@(step*v))>logsumexp(h)-.01*step*(g@v)+1.e-13:
            step*=.5
            if step<1.e-12:raise ArithmeticError
        x-=step*v
    else:raise ArithmeticError
    weights=np.zeros_like(n,dtype=float)
    weights[valid]=w/n[valid]
    z=weights[r]
    np.testing.assert_allclose(z@c,shift/24,atol=1e-10,rtol=0)
    return z


def at(x,y):
    b=x.max(-1,keepdims=True)-x<1e-10
    return b[...,y]/b.sum(-1)


def rescore(a,rep,scope):
    d=rep.reset_index(drop=True)
    score={};metrics=[];rows=[];coverage=[]
    for k in AX:
        score[k]=np.stack([a['%s_%d_%s_%s'%(scope,k,t,b)]for t,b in TAGS],axis=1)
        for t,arm in product(('uniform','half'),['only_real','only_clock','only_disjoint','only_back','only_reverse_clock','joint','erp','interactions']):
            key='%s_%d_%s_%s'%(scope,k,t,arm)
            for truth in ('first','last','y'):
                val=hit(a[key],d[truth+str(k)].to_numpy())
                m=pd.Series(val).groupby(d.person).mean()
                metrics.append(dict(scope=scope,k=k,train=t,model=arm,metric=truth,people=len(m),
                     choices=len(val),**interval(m.to_numpy(),idx(scope,[scope]*len(m),seed=432))))
    for i,s in d.groupby('command'):
        ix=s.index.to_numpy()
        n=len(s)
        ss={k:q[ix]for k,q in score.items()}
        info=dict(scope=scope,person=s.person.iloc[0],command=i,pilot=int(s.pilot.any()),repetitions=n)
        y={k:s['y'+str(k)].iloc[0]for k in AX}
        assert all(s['y'+str(k)].nunique()==1 for k in AX)
        F=np.column_stack([(s['first'+str(k)].to_numpy()==y[k])for k in AX]).astype(int)
        def add(level,axis,policy,values):
            rows.append(dict(**info,level=level,axis=axis,test=policy,
                      **{'m%d'%j:v for j,v in enumerate(values)}))
        def record(level,axis,ok):
            coverage.append(dict(**info,level=level,axis=axis,ok=int(ok)))
        for h,k in enumerate(AX):
            u=F[:,h]>0
            q=at(ss[k],y[k])
            add('partition',k,'native',q.mean(0))
            record('partition',k,u.any()and not u.all())
            if u.any()and not u.all():
                high=q[u].mean(0);low=q[~u].mean(0)
                add('partition',k,'half',(high+low)/2)
                add('partition',k,'uniform',low+(high-low)/k)
        native=np.prod([at(ss[k].sum(0),y[k])for k in AX],axis=0)
        add('full',0,'native',native)
        if n<3:
            for k in AX:record('three',k,False)
            record('both',0,False)
            continue
        j=np.array(list(combinations(range(n),3)))
        c=F[j].sum(1)
        val=np.prod([at(ss[k][j].sum(1),y[k])for k in AX],axis=0)
        add('three_all',0,'native',val.mean(0))
        for h,k in enumerate(AX):
            a0=one_axis(c[:,h],6/k)
            a1=one_axis(c[:,h],3)
            ok=a0 is not None and a1 is not None
            record('three',k,ok)
            if ok:
                add('three',k,'uniform',a0@val)
                add('three',k,'half',a1@val)
        a0=joint_prob(c,False);a1=joint_prob(c,True)
        ok=a0 is not None and a1 is not None
        record('both',0,ok)
        if ok:
            add('both',0,'uniform',a0@val)
            add('both',0,'half',a1@val)
    return pd.DataFrame(rows),pd.DataFrame(coverage),metrics


def summarize(d,c):
    audit=[];out=[];changes=[]
    for (k,t),v in c[c.scope=='held'].groupby(['level','axis']):
        q=v[v.ok==1]
        audit.append(dict(level=k,axis=t,commands=len(v),people=v.person.nunique(),
                    supported=len(q),supported_people=q.person.nunique()))
    for (scope,k),u in d.groupby(['scope','level']):
        for mode in ('all','without_pilot'):
            v=u if mode=='all'else u[~u.person.isin(d.person[d.pilot==1])]
            if v.empty:continue
            for axis in ([0,8,9] if k in ('partition','three')else [0]):
                a=v[v.axis==axis]if axis else v
                if not len(a):continue
                cols=['m%d'%i for i in range(len(TAGS))]
                # Equal weight per command, then per person. Partial axes are retained.
                b=a.groupby(['person','command','test'])[cols].mean()
                b.columns=pd.MultiIndex.from_tuples(TAGS)
                items={name:h.droplevel('test')for name,h in b.groupby(level='test')}
                if 'uniform'in items:
                    items['shift']=items['half']-items['uniform']
                for name,h in items.items():
                    q=h.groupby(level='person').mean()
                    meta=dict(scope=scope,subset=mode,level=k,axis=axis,test=name,
                              commands=len(h),people=len(q))
                    ii=idx(scope,[scope]*len(q),seed=432)
                    for (train,method),x in q.items():
                        out.append(dict(**meta,training=train,model=method,**interval(x.to_numpy(),ii)))
                    for method in ('joint','negative','interactions'):
                        g={t:q[t,method]-q[t,'erp']for t in ('uniform','half')}
                        g['contrast']=g['half']-g['uniform']
                        for t,col in g.items():
                            x=col.to_numpy();pos,neg,p=sign_test(x)
                            changes.append(dict(**meta,training=t,model=method,positive=pos,negative=neg,p=p,
                                          **interval(x,ii)))
    h=pd.DataFrame(changes);h['holm']=np.nan
    core=h.query("scope=='held' and subset=='all' and axis==0 and level in ['partition','three'] and test=='shift' and training=='contrast' and model=='joint'").sort_values('p')
    if len(core):
        h.loc[core.index,'holm']=np.minimum(1,np.maximum.accumulate(core.p.to_numpy()*np.arange(2,2-len(core),-1)))
    tab(432,'support',audit);tab(432,'tasks',out);tab(432,'effects',h.to_dict('records'))
    print(pd.DataFrame(audit).to_string(index=False))
    print(h[h.holm.notna()].round(5).to_string(index=False))
    print(h.query("subset=='all'and axis==0 and model=='joint'and training=='half'").pivot(
                index=['scope','level'],columns='test',values='estimate').round(5).to_string())


def run():
    d=records(8);rep=d[d.test==1]
    with np.load(OUT/'scores.npz')as a:inputs=dict(a)
    data=[];coverage=[];metrics=[]
    for scope in ('held','local'):
        if not all('%s_%d_half_joint'%(scope,k)in inputs for k in AX):continue
        y,c,m=rescore(inputs,rep,scope)
        data.append(y);coverage.append(c);metrics.extend(m)
    all_data=pd.concat(data,ignore_index=True);cov=pd.concat(coverage,ignore_index=True)
    all_data.to_csv(OUT/'predictions.csv',index=False)
    cov.to_csv(OUT/'counts.csv',index=False)
    src=pd.read_csv(HOME/'coverage.csv')
    vals=src.groupby(['tag','test']).agg(people=('person','nunique'),commands=('person','size'),
          **{key:(key,'sum')for key in ['known','events','physical','total','remainder','unsupported','invalid','used']})
    tab(432,'input',vals.reset_index().to_dict('records'))
    tab(432,'mechanism',metrics)
    summarize(all_data,cov)


if __name__=='__main__':run()
