"""Disjoint late 6/12/24 Hz activity along inferred perpendicular control axes."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from controller import Replay
from wide_data import stg_blocks,fer_blocks,split
import learned_laws as laws
from softmax import Logistic
from stats_common import describe,holm
from scalp import BANDS
EARLIER=[t+str(k) for t in 'BC' for k in BANDS]
FIELDS=EARLIER+['offset','lag']
EXTRA={'Base':[],'D6':['D6'],'D12':['D12'],'D24':['D24'],'Flanks':['D6','D24'],'All':['D6','D12','D24']}
TESTS=[('D12','Base'),('D12','D6'),('D12','D24'),('All','Flanks'),('All','D12')]

def signs(y,edges):
    y=np.asarray(y);u=np.asarray(edges)
    return np.where((u>0)&((u-1)//2!=(y-1)//2),np.where(u%2,1,-1),0)

def fields(pre,idx,k,ref,prior):
    a=pre[:idx,:,:,k]
    m=a.mean(0);s=a.std(0)
    if np.any(s<=0):raise ValueError('Zero prehistory SD')
    z=np.arcsinh((pre[idx,:,:,k]-m)/s)
    mean=ref[0,k];sd=np.sqrt(ref[1,k]-mean*mean)
    row={letter+str(hz):z[i,h] for i,letter in enumerate('BCD') for h,hz in enumerate(BANDS)}
    row.update(offset=np.arcsinh((m[2,1]-mean)/sd),lag=np.arcsinh((pre[prior,2,1,k]-m[2,1])/s[2,1]))
    return row

def process(b,model,source=False):
    mem=Replay(2);prev={};out=[]
    pre=np.moveaxis(b.pre.astype(float),2,3)@model.w.T
    assert pre.shape==(len(b.run),3,3,2)
    for i,y in enumerate(b.command):
        if b.run[i]>1:ref=mem.references()[model.ref]
        if b.run[i]==3:
            k=1-(y-1)//2
            v=fields(pre,i,k,ref,prev[y])
            v.update(axis='xy'[k],prompt=y,person=b.person)
            out.append(v)
        # In a stream this packet first arrives after emitting the features.
        x=b.steps[i].astype(float)@model.w.T
        if source and b.run[i]==3:
            r=(x.sum(0)-len(x)*ref[0])/np.sqrt(ref[1]-ref[0]**2)
            edge=0 if len(x)==151 else (np.stack([r,-r],axis=1).argmax()+1)
            out[-1]['proxy']=int(signs(y,edge))
        mem.observe(y,x)
        prev[y]=i
    return out

def train(src):
    q=src[src.proxy!=0].copy()
    w=1/q.groupby('person').proxy.transform('size').values
    params={};rows=[]
    for name,extra in EXTRA.items():
        ids=FIELDS+extra
        x=q[ids].to_numpy();y=(q.proxy.to_numpy()>0).astype(int)
        fit=Logistic().fit(np.vstack([x,-x]),np.r_[y,1-y],np.r_[w,w])
        v=fit.B[:,1]-fit.B[:,0]
        raw=v[1:]/fit.scale
        intercept=v[0]-fit.mean@raw
        assert abs(intercept)<1e-9
        params[name]=(ids,raw)
        rows.append(dict(method=name,n=len(q),people=q.person.nunique(),intercept=intercept,
                         **dict(zip(ids,raw)),grad=fit.maxgrad))
    return params,rows

def held(base,ds,division,bank,people):
    if ds=='Stieger':groups=[('MI',stg_blocks(base,people))]
    else:groups=[(t,fer_blocks(base,people,t)) for t in ('MI','MIOSA','MIOSA1','MIOSA2','OSA')]
    all_rows=[]
    for task,blocks in groups:
        for b in blocks:
            use,_=laws.choose(b,bank)
            rows=process(b,bank[use])
            actual=signs(b.command[-25:],b.actual[-25:])
            all_rows.extend(dict(**r,actual=a,task=task,idx=use) for r,a in zip(rows,actual,strict=True))
    return pd.DataFrame(all_rows)

def evaluate(d,params,key):
    pred={name:d[cols].to_numpy()@w for name,(cols,w) in params.items()}
    q=d.actual.to_numpy()
    for name,z in pred.items():
        d[name+'_loss']=1000*np.logaddexp(0,-q*z)
        d[name+'_acc']=50+50*np.sign(q*z)
        d[name+'_brier']=2000*np.exp(-2*np.logaddexp(0,q*z))
    out=[];diff=[];checks=[]
    for task,g in [('all',d)]+([] if key['dataset']=='Stieger' else list(d.groupby('task'))):
        for axis,x in [('both',g)]+list(g.groupby('axis')):
            tag=dict(**key,task=task,axis=axis)
            sel=x[x.actual!=0]
            co={}
            for i,j in [(6,12),(6,24),(12,24)]:
                co[f'r{i}_{j}']=np.corrcoef(x[f'D{i}'],x[f'D{j}'])[0,1]
            for band in BANDS:
                v=x[f'D{band}']*x.actual
                co[f'all_signed{band}']=v.groupby(x.person).mean().mean()
            checks.append(dict(**tag,people=x.person.nunique(),trials=len(x),selected=len(sel),
                               positive=sum(sel.actual>0),**co))
            m=sel.groupby('person').mean(numeric_only=True)
            for name in params:
                out.append(dict(**tag,method=name,n=len(m),loss=m[name+'_loss'].mean(),
                    accuracy=m[name+'_acc'].mean(),brier=m[name+'_brier'].mean()))
            if axis!='both':continue
            for name,base in TESTS:
                main=key['split']=='primary' and task=='all'
                diff.append(dict(**tag,model=name,base=base,primary=main,**describe(m[base+'_loss']-m[name+'_loss'])))
    return out,diff,checks

def run(base,dest):
    dest.mkdir(exist_ok=True,parents=True)
    study=stg_blocks(base,split()[0]);stg=laws.stieger()
    src=pd.DataFrame([r for b in study for r in process(b,stg,True)])
    assert len(src)==4200
    model,coef=train(src)
    frames=[[],[],[]]
    for ds,label,people,expected in [('Stieger','primary',split()[1],8200),('Forenzo','primary',range(2,26,2),4425),
                                    ('Forenzo','reverse',range(1,26,2),4800)]:
        bank=[stg] if ds=='Stieger' else laws.forenzo(label)
        rows=held(base,ds,label,bank,people)
        assert len(rows)==expected
        results=evaluate(rows,model,dict(dataset=ds,split=label))
        for buf,part in zip(frames,results,strict=True):buf.extend(part)
    tab,res,check=map(pd.DataFrame,frames)
    assert res.primary.sum()==10
    res.loc[res.primary,'holm']=holm(res.loc[res.primary,'p'])
    for name,data in [('coefficients',pd.DataFrame(coef)),('scores',tab),('changes',res),('coverage',check)]:
        data.to_csv(dest/(name+'.csv'),index=False)
    print(res[res.primary][['dataset','model','base','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
    print(tab.query('task=="all" and axis=="both"').round(4).to_string(index=False))
    print(check.query('task=="all" and axis=="both"').round(4).to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
