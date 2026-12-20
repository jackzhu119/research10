"""Decompose matched assignment contrasts at fixed frontal and broadband activity."""
from pathlib import Path
import sys,json
import pandas as pd
import numpy as np
from controller import MAPS
from octave import signs
from public_files import ROOT
from stieger_eeg import digest
from assignment_spectrum import jobs,CONFIG
from source_attribution import location
from sham_projection import evaluate
from scalp_source import CHECK
from stats_common import describe,holm
from detection_limits import sensitivity

TAGS=['total','alpha','high','other','cos_alpha','lowpass','log_high']
MASKS={'None':slice(0,0),'Frontal':slice(0,12),'Broadband':slice(12,20),'Unnamed':slice(20,28),
       'WithoutUnnamed':slice(0,20),'Full':slice(0,28)}
REMOTE=np.setdiff1d(np.arange(62),CHECK)

def covariates(f):
    a=f['monitor'][:,2].copy()
    assert np.all(a[:,:,1]>0)
    a[:,:,1]=np.log(a[:,:,1])
    eye=a[:,:3][:,:,[0,1,2,5]].reshape(len(a),12)
    unknown=a[:,3:,:2].reshape(len(a),8)
    grid=f['scalp_D'][:,REMOTE,:]
    high=np.column_stack([f['high_log'][:,2],grid[:,:,1].mean(1),grid[:,:,3].mean(1)])
    x=np.column_stack([eye,high,unknown])
    assert x.shape==(len(a),28) and np.isfinite(x).all()
    return x

def predictors(f,k,mode):
    w=np.asarray(MAPS[mode][k],float)
    full=f['amplitude'][:,2]@w
    g=full.std()
    scale=lambda key,i:(f[key][:,2,:,i].sum(-1)@w)
    alpha=scale('fourier',slice(1,4)); high=scale('fourier',slice(6,8))
    alt=scale('cosine',slice(1,4))
    low=f['low'][:,2]@w
    h=f['high_log'][:,2]@w
    return np.column_stack([full/g,alpha/g,high/g,(full-alpha-high)/g,alt/g,low/g,h/h.std()])

def aggregate(base):
    data={}
    for j,(ds,path,p,v,task,h) in enumerate(jobs(base)):
        if task not in ('MIOSA1','MIOSA2'):continue
        saved=location(base,ds,path.name)
        r=json.loads(saved.with_suffix('.json').read_text())
        assert r['sha256']==h and r['hash']==digest(saved)
        with np.load(path) as q,np.load(saved) as cache:
            y=q['Y'];w=signs(y,q['U'])
            f={name:cache[name] for name in cache}
        z=covariates(f)
        for k in [0,1]:
            use=(y-1)//2!=k
            for mode in ('MI','OSA'):
                bucket=data.setdefault((mode,p,k,CONFIG[task][k]==mode),[])
                features=predictors(f,k,mode)
                bucket.append((features[use],w[use],z[use],5*j+y[use],np.full(use.sum(),v)))
    assert len(data)==25*2*2*2
    return data

def measure(data):
    out=[];diagnostics=[]
    for (mode,p,k,active),batch in data.items():
        a,w,z,g,v=[np.concatenate(q) for q in zip(*batch)]
        dates,ix,n=np.unique(v,return_inverse=True,return_counts=True)
        mass=100./(len(dates)*n[ix])
        for name,mask in MASKS.items():
            stats,check=evaluate(a,w,z[:,mask],g,mass)
            key=dict(person=p,mode=mode,axis='xy'[k],active=active,nuisance=name)
            diagnostics.append(dict(**key,**check))
            for stage,terms in stats.items():
                np.testing.assert_allclose(terms[0],terms[1:4].sum(),atol=1e-7)
                out.append(dict(**key,stage=stage,**dict(zip(TAGS,terms))))
    return pd.DataFrame(out),pd.DataFrame(diagnostics)

def run(base,dest):
    data=aggregate(base)
    d,q=measure(data)
    dest.mkdir(exist_ok=True,parents=True)
    order=['nuisance','mode','stage','person']
    by=d.groupby(order+['active'])[TAGS].mean()
    delta=by.xs(True,level='active')-by.xs(False,level='active')
    check=pd.read_csv(ROOT/'results/S56/effects.csv')
    res=[]
    for (name,mode,stage),g in delta.groupby(level=['nuisance','mode','stage']):
        for term,s in g.items():
            if stage=='raw':
                ref=check[(check.group=='Crossed_'+mode)&(check.basis=='fourier')&(check.component==term)]
                if len(ref):np.testing.assert_allclose(s.mean(),ref.estimate.item(),atol=1e-9)
            primary=name=='Full' and ((term in ('total','alpha') and stage=='residual') or (term=='total' and stage=='extra'))
            row=dict(nuisance=name,mode=mode,stage=stage,component=term,contrast=mode+'_'+stage+'_'+term,primary=primary)
            if name=='Full':row.update(describe(s))
            else:row.update(n=len(s),estimate=s.mean(),sd=s.std())
            res.append(row)
    for label in ('total','alpha'):
        a=delta.loc['Full','MI','residual'][label]
        b=delta.loc['Full','OSA','residual'][label]
        res.append(dict(nuisance='Full',mode='MI_minus_OSA',stage='residual',component=label,
                        contrast='direct_residual_'+label,primary=True,**describe(a-b)))
    t=pd.DataFrame(res)
    assert t.primary.sum()==8
    t.loc[t.primary,'holm']=holm(t.loc[t.primary,'p'])
    assert q.dof.min()>0
    qc=q.groupby('nuisance')[['rows','cells','rank','dof','weight_max']].agg(['min','mean','max'])
    qc.columns=['_'.join(x) for x in qc.columns]
    qc.to_csv(dest/'support.csv')
    t.to_csv(dest/'effects.csv',index=False)
    pd.DataFrame(sensitivity(t,'S57')).to_csv(dest/'sensitivity.csv',index=False)
    print(t[t.primary][['contrast','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
    print(t[t.nuisance=='Full'].pivot(index='component',columns=['mode','stage'],values='estimate').round(3).to_string())
    print(qc[['rank_mean','dof_min','dof_mean','weight_max_max']])

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
