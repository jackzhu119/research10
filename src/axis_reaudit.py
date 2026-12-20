"""Independent block computations for the S38 signed transport procedure."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import tempfile
import numpy as np
import pandas as pd
from repr_blocks import READERS,jobs,ROOT
from axis_transfer import fit,evaluate,logits,split,EXCHANGE,MAPS
from clock_exit import models
from stats_common import describe

def variables(b,rep,w=None):
    route='H' if b.dim==1 else ('HH' if b.dataset=='Stieger' else 'HV')
    law={'base':('carry',route,750)}
    a=b.project(rep,w)
    ix,table=models(a,law)
    _,cal=models(a,law,2)
    pre=b.early(rep,w)
    mu=table['base'][...,0]
    sd=np.sqrt(table['base'][...,1]-mu*mu)
    fixed=cal['base'][0];f=fixed[:,0]
    prior=[]
    for i in ix:
        last=np.flatnonzero(a.command[:i]==a.command[i])
        prior.append(pre[last[-1],2] if len(last) else np.full(b.dim,np.nan))
    values=np.arcsinh((pre[ix]-mu[:,None,:])/sd[:,None,:])
    return ix,dict(B=values[:,0],C=values[:,1],D=values[:,2],
         Frozen=np.arcsinh((pre[ix,2]-f)/np.sqrt(fixed[:,1]-f*f)),
         Prior=np.arcsinh((np.stack(prior)-mu)/sd),
         proxy=(np.stack([a.x[i].mean(0) for i in ix])>mu).astype(int))

def frame(b):
    ix,x=variables(b,'mean_amplitude')
    x['Exchanged']=variables(b,'mean_amplitude',np.array(MAPS[EXCHANGE[b.task]]))[1]['D'] if b.task in EXCHANGE else np.full_like(x['D'],np.nan)
    later=x if b.axis!='LR' else variables(b,'linear_amplitude')[1]
    k=len(ix);dim=b.dim
    comp=np.tile(np.arange(dim),k)
    cmd=np.repeat(b.command[ix],dim);u=np.repeat(b.actual[ix],dim)
    on=comp==(cmd-1)//2
    obs=(u>0)&(comp==(u-1)//2)
    ds=b.dataset if b.dataset!='Stieger' else ('early' if b.visit<=4 else 'later')
    tags=dict(person=b.person,visit=b.visit,dataset=ds,task=b.task,block=b.group,
             component=np.where((comp==1)|(b.axis=='UD'),'y','x'),edge=u,hit=u==cmd,
             positive=np.where(obs,u%2,-1),request=on*np.where(cmd%2,1,-1),
             nsteps=np.repeat(b.n[ix],dim),chosen=obs)
    tags['group']='1D' if dim==1 else np.where(on,'requested','perpendicular')
    for name,v in x.items():
        tags[name]=v.ravel()
        if name!='Exchanged':tags['corrected_'+name]=later[name].ravel()
    return pd.DataFrame(tags)

def collect(job):
    base,ds,p,training=job
    ans=[]
    for b in READERS[ds](base,p):
        if training and (b.dim!=1 or b.visit>4):continue
        ans.append(frame(b))
    return training,pd.concat(ans,ignore_index=True)

def revised(z):
    copy=z.copy()
    for name in z:
        if name.startswith('corrected_'):copy[name[len('corrected_'):]]=z[name]
    return copy

def recover(src,held,dest):
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp);beta=fit(src,t);evaluate(held,beta,t)
        logs=[]
        for name,fields,tol in [('coverage',[],0.),('coefficients',['command','drive'],1.e-5),
                  ('scores',['mean','median','sd'],.01),('changes',['estimate','median'],.01)]:
            old=pd.read_csv(ROOT/f'results/S38/{name}.csv')
            new=pd.read_csv(t/(name+'.csv'))
            assert len(old)==len(new)
            keys=[s for s in old if old[s].dtype.kind in 'Ob']
            pd.testing.assert_frame_equal(old[keys],new[keys])
            if name=='coverage':pd.testing.assert_frame_equal(old,new)
            if 'n' in old:np.testing.assert_array_equal(old.n,new.n)
            err=max([abs(old[k]-new[k]).max() for k in fields]+[0.])
            logs.append(dict(result=name,rows=len(old),compared_fields=' '.join(fields) if fields else 'all',
                             maximum_absolute=err,limit=tol,match=err<=tol))
    d=pd.DataFrame(logs)
    d.to_csv(dest/'recovery.csv',index=False)
    print(d.to_string(index=False))
    assert d.match.all()
    return beta

def compare(held,new,oldbeta,betas):
    assert np.array_equal(held.chosen,new.chosen)
    sel=new.chosen.to_numpy()
    d=new.loc[sel,['dataset','person','component','positive','group']].copy()
    old=logits(held,oldbeta)['Joint'][sel]
    out=[]
    for model,z in [('S38',old)]+[(k,logits(new,beta)['Joint'][sel]) for k,beta in betas.items()]:
        v=d.copy()
        true=2*d.positive.values-1
        v['model']=model
        v['loss']=1000*np.logaddexp(0,-true*z)
        v['accuracy']=50+50*np.sign(true*z)
        v['brier']=2000*(1/(1+np.exp(true*z)))**2
        v['switch']=np.sign(z)!=np.sign(old)
        out.append(v)
    r=pd.concat(out,ignore_index=True)
    effects=[]
    for (ds,group,axis),q in r.groupby(['dataset','group','component']):
        for key in ['loss','accuracy','brier']:
            m=q.groupby(['person','model'])[key].mean().unstack()
            for name in m.columns.drop('combined'):
                diff=(m.combined-m[name])*(1 if key=='accuracy' else -1)
                effects.append(dict(dataset=ds,group=group,axis=axis,metric=key,alternative=name,
                        fitted=m.combined.mean(),other=m[name].mean(),**describe(diff)))
    return pd.DataFrame(effects),r.groupby(['dataset','group','component','model']).agg(cases=('switch','size'),changed=('switch','sum')).reset_index()

def run(base,dest,n):
    dest.mkdir(exist_ok=True,parents=True)
    train,test=split()
    inputs=[(*j,j[1]=='Stieger' and j[2] in train) for j in jobs(base) if j[1]!='Wang']
    with ProcessPoolExecutor(max_workers=n) as pool:d=list(pool.map(collect,inputs))
    src,held=(pd.concat([v for k,v in d if k==b],ignore_index=True) for b in [True,False])
    oldbeta=recover(src,held,dest)
    newsrc,new=revised(src),revised(held)
    betas={'combined':fit(newsrc,dest)}
    evaluate(new,betas['combined'],dest)
    for axis in ['x','y']:
        t=dest/axis;t.mkdir(exist_ok=True)
        betas[axis]=fit(newsrc[newsrc.component.eq(axis)],t)
    paired,changed=compare(held,new,oldbeta,betas)
    paired.to_csv(dest/'comparison.csv',index=False)
    changed.to_csv(dest/'hard_decisions.csv',index=False)
    old=pd.read_csv(ROOT/'results/S38/changes.csv')
    fresh=pd.read_csv(dest/'changes.csv')
    delta=fresh[fresh.primary].copy()
    delta['old_estimate']=old.loc[delta.index,'estimate']
    delta['delta']=delta.estimate-delta.old_estimate
    delta.to_csv(dest/'delta.csv',index=False)
    assert not changed.loc[changed.group=='perpendicular','changed'].any()
    print(delta[['dataset','task','base','estimate','delta','holm']].round(6).to_string(index=False))
    print(paired.query("metric=='loss' and alternative=='S38' and group in ['1D','perpendicular']")[['dataset','group','axis','estimate','lo','hi']].round(5).to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
