"""S116. Score only after all predictions are fixed. No target-specific schedule."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
import numpy as np
from device_order import antecedents
from state_graph import Stream
from shin_source import source
from shin_validation import jobs
from transfer_audit import extract
from first_update import Program,Reader,local_oracle
from exit_balance import paths
from memory_boundary import law
from repr_blocks import stieger
from stats_common import describe,holm

def evaluate(tag,program,prior,x,y,pos):
    w=program.names;n=8
    r=Reader(program,prior,x[:w],y[:w])
    a=np.arange(n)
    f=np.array([q[0] for q in x[w+1:w+n+1]])
    p=pos[w+1:w+n+1]
    center=p==2047.5
    off=abs(p-np.rint(p))>=1.e-6
    p=np.where(off,p,np.rint(p))
    predictions=[];count=[];classes=[]
    for i in a:
        q,l=r.observe(x[w+i],f[i],p[i])
        predictions.append(q);count.append(l);classes.append(len(r.live))
    target=y[w:w+n]-1
    out=[]
    for lag,pr,sup in [('next',np.stack([q[-1] for q in predictions]),np.array(count)),
                       ('end',predictions[-1],np.full(n,count[-1]))]:
        by=pr==pr.max(1,keepdims=True);mode=by/by.sum(1,keepdims=True)
        cla=pr if w==2 else np.column_stack([pr[:,:2],pr[:,2:].sum(1)])
        top=cla==cla.max(1,keepdims=True)
        ct=np.minimum(target,2)
        out.append(dict(**tag,lag=lag,events=n,correct=mode[a,target].sum(),mass=pr[a,target].sum(),
          correct_class=(top[a,ct]/top.sum(1)).sum(),axis_correct=(mode[a,target]+mode[a,target^1]).sum(),
          support=(sup>0).sum(),truth=(pr[a,target]>0).sum(),singleton=(pr.max(1)==1).sum(),
          singleton_error=((pr.max(1)==1)&(pr[a,target]==0)).sum(),unique_class=(cla.max(1)==1).sum(),
          class_error=((cla.max(1)==1)&(cla[a,ct]==0)).sum(),final_classes=classes[-1],
          single_path=int(classes[-1]==1),full_truth=int((predictions[-1][a,target]>0).all() and
          tuple(np.minimum(target+1,3)) in r.live)))
    if prior=={()}:
        d=local_oracle(program,x[:w+n],y[:w+n],f,p)
        oracle=dict(**tag,events=n,half_screen=center.any(1).sum(),other_fraction=(off&~center).any(1).sum(),**dict(zip(['distinct_affine','continuous_split','screen_split','true_split','true_value'],d.sum(0),strict=True)))
    else:oracle=None
    return out,oracle

def device(path,p):
    data={};motion={}
    for z in jobs(path,[p]):
        h=z[3]
        if h in data:continue
        _,_,_,d,x,m,T,start,_=extract(z)
        data[h]=Stream(m,T,start,d.command,x,d.edge[-1]<0)
        motion[h]=np.array([q[0] for q in d.positions[:11]])[:,None]
    for h,s in data.items():
        prior=antecedents({k:v for k,v in data.items() if k!=h},s.initial,s.m)
        tag=dict(person=p,dataset='Shin',axis='LR',kind='cold' if s.initial[1]==0 else 'linked')
        yield evaluate(tag,Program(1,s.m,2047.5*.128/s.feedback),prior,[q[:,None] for q in s.packets],s.command,motion[h])

def unit(job):
    base,correction,path,ds,p=job
    if ds=='Shin':return list(device(path,p))
    out=[]
    for b in stieger(base,p,correction):
        rep,rule=law(b)
        assert rule[1] in ('H','HH') and rule[2]==750
        a=b.project(rep)
        q=paths(base,b,True)
        pos=np.array([z[1] for z in q[:13]])+2047.5
        assert b.run[12]==1
        tag=dict(person=p,dataset=ds,axis=b.axis,kind='cold')
        out.append(evaluate(tag,Program(b.dim,750,54.6),{()},a.x,b.command,pos))
    return out

def summarize(t,d,dest):
    keys=['dataset','axis','kind']
    a=d.groupby(keys).sum(numeric_only=True).drop(columns='person')
    a.to_csv(dest/'oracle.csv')
    print(a.to_string())
    keys+=['lag']
    fields=[k for k in t if k not in keys+['person']]
    g=t.groupby(keys);s=g[fields].sum().join(g.person.nunique().rename('people')).join(g.size().rename('runs'))
    u=t.groupby(keys+['person'])[fields].sum()
    for k in fields[1:-3]:s['macro_'+k]=(100*u[k]/u.events).groupby(level=keys).mean()
    s=s.reset_index()
    s.to_csv(dest/'all.csv',index=False)
    print(s[['dataset','axis','kind','lag','runs','macro_correct','macro_correct_class','macro_support','singleton_error','single_path','full_truth']].round(3).to_string(index=False))
    effects=[]
    for (ds,axis),a in t.query("kind=='cold' & lag=='next'").groupby(keys[:2]):
        q=a.groupby('person')[['correct','events']].sum()
        effects.append(dict(dataset=ds,axis=axis,**describe(100*q.correct/q.events-(25 if axis=='2D' else 50))))
    p=pd.DataFrame(effects);p['holm_sign']=holm(p.sign_p)
    p.to_csv(dest/'primary.csv',index=False)
    print(p[['dataset','axis','n','estimate','lo','hi','positive','holm_sign']].round(5).to_string(index=False))

def run(base,correction,folder,tmp,dest,workers):
    path,_=source(folder)
    j=[(base,correction,path,ds,p) for ds,n in [('Shin',10),('Stieger',62)] for p in range(1,n+1)]
    with ProcessPoolExecutor(workers) as pool:
        all_results=[z for res in pool.map(unit,j) for z in res]
    assert len(all_results)==101+598*6
    t=pd.DataFrame([row for records,_ in all_results for row in records])
    d=pd.DataFrame([q for _,q in all_results if q is not None])
    tmp.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    t.to_csv(tmp/'first.csv.gz',index=False)
    d.to_csv(tmp/'first_oracle.csv.gz',index=False)
    summarize(t,d,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:6]),int(sys.argv[6]))
