"""S238. Fixed-choice recency vs trial lag, selection count, exact templates."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from thapa_history import streamed,corrected,smoothed
from thapa_native import KEY,ROOT
from thapa_audit import trials
from choice_logit import histories,combine,fit,logp,tie_score
from choice_types import stack_encode

SPECS=dict(base='P',rank='PR',lag='PL',count='PC',full='PRLC',
    no_rank='PLC',no_lag='PRC',no_count='PRL',dynamics='PRLCDT')
FAMILY=[('rank','base'),('rank','lag'),('rank','count'),('full','no_rank'),
        ('full','no_lag'),('full','no_count'),('dynamics','full')]
def fragments(u):return u.groupby(KEY+['segment'],sort=False)
def schedule(u,planned):
    """Match held segments only to *complete* day-one segments or entire runs,
    same length. Also exact substring matches against day-one valid segments."""
    d=[];lags=[];cycles=[]
    whole={}
    for key,v in u.groupby(KEY):
        whole[key]=(v.trial.tolist()==list(range(1,1+planned[key])))
    for (p,day,run,seg),g in fragments(u):
        y=g.y.values.astype(int);r=stack_encode(y,4)[0]
        for kind,v in [('physical',y),('ordinal',r[r>=0])]:
            if len(v):
                d.append(dict(p=p,day=day,run=run,kind=kind,full=whole[p,day,run],slots=planned[p,day,run],n=len(v),s=bytes(v.astype('uint8'))))
        for i in range(1,len(g)):
            lags.append(dict(cohort='train' if day==1 else 'held',lag=i,hits=(y[i:]==y[:-i]).sum(),n=len(y)-i))
        for j in range(0,len(y)-3):
            cycles.append(dict(cohort='train' if day==1 else 'held',start=j==0,slot1=int(g.trial.iloc[j])==1,
                             permutation=len(set(y[j:j+4]))==4))
    a=pd.DataFrame(d);rows=[]
    for q in a[a.day>1].itertuples():
        for whose,sel in [('self',a.p==q.p),('other',a.p!=q.p)]:
            for name in ['segments','complete','complete30']:
                if name.startswith('complete') and not q.full:continue
                if name=='complete30' and q.slots!=30:continue
                tr=a[sel&(a.kind==q.kind)&(a.day==1)]
                if name.startswith('complete'):tr=tr[tr.full]
                if name=='complete30':tr=tr[tr.slots==30]
                rows.append(dict(population=name,kind=q.kind,pool=whose,length=q.n,any_train=len(tr)>0,eligible=(tr.n==q.n).any(),
                       exact=(tr.s==q.s).any(),substring=any(q.s in s for s in tr.s)))
    a=pd.DataFrame(rows)
    h=a.groupby(['population','kind','pool','length']).agg(queries=('exact','size'),training=('any_train','sum'),
              equal_length=('eligible','sum'),matches=('exact','sum'),substring=('substring','sum'))
    return h,pd.DataFrame(lags).groupby(['cohort','lag']).sum(),pd.DataFrame(cycles).groupby(['cohort','start','slot1']).permutation.agg(['size','sum','mean'])

def design(u):
    pieces=[];meta=[]
    for key,g in fragments(u):
        y=g.y.values.astype(int)
        lag,r,c,seen=histories(y,4)
        f=np.flatnonzero(seen==4)
        if not len(f):continue
        q=g.iloc[f].copy()
        pr=r[f-1,y[f-1]]
        assert (seen[f-1]>=3).all()
        q['raw_rank']=r[f,y[f]];q['rank_prev']=pr
        q['old_vs_rare']=np.take_along_axis(c[f],r[f].argmax(1)[:,None],axis=1)[:,0]>c[f].min(1)
        q['inequality']=np.ptp(c[f],axis=-1)
        assert np.all(q.previous.values==y[f-1])
        phy=4*q.previous.values[:,None]+np.arange(4)
        code=np.eye(4)[r[f]]
        d=dict(P=np.eye(16)[phy],R=code,L=np.log(lag[f])[...,None],
               C=(c[f]-c[f].mean(1,keepdims=True))[...,None],
               D=np.eye(16)[4*pr[:,None]+r[f]],
               T=code*q.trial.to_numpy()[:,None,None]/30)
        pieces.append(d);meta.append(q)
    return pd.concat(meta,ignore_index=True),{k:np.concatenate([p[k]for p in pieces])for k in pieces[0]}

def baselines(tr,y,d):
    freq=smoothed(np.bincount(y[tr],minlength=4))
    b=(d['R'][tr,y[tr]]).sum(0)
    a=d['P'][tr,y[tr]].sum(0).reshape(4,4)
    return dict(marginal=np.broadcast_to(np.log(freq),(len(y),4)),transition=np.log(d['P']@smoothed(a).ravel()),
                rank_hist=np.log(d['R']@smoothed(b)))
def predict(v,d,scope):
    y=v.y.values.astype(int);eligible=v.day.gt(1).values
    w={k:np.full((len(v),4),np.nan)for k in [*SPECS,'marginal','transition','rank_hist']}
    fits=[]
    for p in v.loc[eligible,'person'].unique():
        same=(v.person==p).values
        tr=(v.day==1).values&(same if scope=='self' else ~same)
        te=eligible&same
        assert tr.any()
        for k,a in baselines(tr,y,d).items():w[k][te]=a[te]
        for name,model in SPECS.items():
            a=combine({k:d[k][tr]for k in model},model)
            b=combine({k:d[k][te]for k in model},model)
            beta,gap=fit(a,y[tr]);w[name][te]=logp(b,beta)
            fits.append(dict(person=p,scope=scope,model=name,n=tr.sum(),bound=gap))
    sub=v[eligible].reset_index(drop=True)
    assert all(np.isfinite(a[eligible]).all()for a in w.values())
    z={k:a[eligible]for k,a in w.items()}
    z.update(oldest=d['L'][eligible,:,0],rare=-d['C'][eligible,:,0])
    return sub,z,fits

def summarize(sub,z,scope):
    p=sub.person.values;y=sub.y.to_numpy(int)
    conflict=sub.old_vs_rare.values
    for method,a in z.items():
        ac=tie_score(a,y);ll=a[np.arange(len(y)),y]+np.log(4.)
        if method in ['oldest','rare']:ll=ll*0+np.nan
        else:np.testing.assert_allclose(np.exp(a).sum(1),1.,rtol=0,atol=1e-12)
        for name,i in [('all',np.ones(len(p),bool)),('conflict',conflict),('agree',~conflict)]:
            for j in np.unique(p):
                sel=i&(p==j)
                if sel.any():
                    yield dict(person=j,scope=scope,method=method,subset=name,n=sel.sum(),
                           accuracy=ac[sel].mean(),nats=ll[sel].mean())
def main(base):
    out=ROOT/'results/S238';out.mkdir(exist_ok=True)
    pri=base/'s238';pri.mkdir(exist_ok=True)
    t=trials(base)
    u,_=streamed(t)
    m,l,c=schedule(u,t.groupby(KEY).size().to_dict())
    m.to_csv(out/'templates.csv');l.to_csv(out/'lag.csv');c.to_csv(out/'cycles.csv')
    v,d=design(u);results=[];fits=[];effects=[]
    for name in ['self','others']:
        sub,z,f=predict(v,d,name)
        results.extend(summarize(sub,z,name));fits.extend(f)
        np.savez_compressed(pri/(name+'.npz'),**z)
    sub.to_csv(pri/'held.csv',index=False)
    a=pd.DataFrame(results);a.to_csv(pri/'people.csv',index=False)
    b=pd.DataFrame(fits);b.to_csv(pri/'fits.csv',index=False)
    b.groupby(['scope','model']).agg(fits=('bound','size'),worst_objective_gap_per_train_row=('bound','max'),
                                   min_count=('n','min'),max_count=('n','max')).to_csv(out/'fit.csv')
    for name,w in a[a.subset=='all'].groupby('scope'):
        q=w.pivot(index='person',columns='method',values='nats')
        effects.append(corrected({m+'-'+k:q[m]-q[k] for m,k in FAMILY}).assign(scope=name))
    x=pd.concat(effects);x.to_csv(out/'tests.csv',index=False)
    f=a.groupby(['scope','subset','method']).agg(people=('n','size'),trials=('n','sum'),accuracy=('accuracy','mean'),nats=('nats','mean'))
    f.to_csv(out/'summary.csv')
    v['cohort']=np.where(v.day==1,'training','held')
    q=v.groupby(['cohort','old_vs_rare','raw_rank']).size().rename('trials');q.to_csv(out/'ranks.csv')
    v.groupby(['cohort','previous','y','raw_rank']).size().rename('trials').to_csv(out/'transitions.csv')
    v.groupby(['cohort','inequality']).size().rename('trials').to_csv(out/'range.csv')
    print(m.loc['complete'].groupby(['kind','pool']).sum().to_string());print(c.to_string())
    print(f.loc['self','all'].round(4).to_string())
    print(x[['scope','test','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(5).to_string(index=False))
    print(f.loc['self','conflict'].loc[['rank','lag','full','count','oldest','rare']].round(4).to_string())
if __name__=='__main__':main(Path(sys.argv[1]))
