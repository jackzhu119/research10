"""S165. A full four-action task and its dependent three-action projection."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from multisite_source import sha
from translation import train,alternatives
from quota import normalize,outcomes
from choice_score import metrics,differences,eligible
from mi_four import tangent
from blind_energy import score
from blind_energy_eval import masked,supervised
from unknown_order import fraction
from external_signals import write
from stats_common import describe,holm

def subject(base,key,p):
    root=base/(key+'Inputs');t=pd.read_csv(root/'receipts.csv')
    for r in t[t.person==p].sort_values('day').itertuples():
        f=root/r.file
        if sha(f)!=r.sha256 or f.stat().st_size!=r.bytes:raise ValueError
        with np.load(f) as v:yield r.day,{k:v[k] for k in v.files}

def save_model(z,tag,m):
    for k,b in dict(**vars(m.model),center=m.center,G=m.G,scale=m.a,held=m.held,fold=m.fold).items():
        z[tag+k]=b

def exclude(lp,k):
    """Past-only distribution after one physical action. Reset each group."""
    n,d=lp.shape
    if not 1<k<=d:raise ValueError
    a=np.full((n+1,k),-np.log(k))
    for j in range(k):
        a[1:,j]=logsumexp(np.delete(lp,j,axis=1),axis=1)-np.log(d-1)
    a[::d]=-np.log(k)
    return normalize(a)

def phase(c,s,k,lag=0):
    h=score(masked(tangent(c,np.eye(c.shape[-1])),k),k)
    b=supervised(masked(s,k),k)
    def get(z):return 100*np.mean([fraction(v,(lag-i)%k) for i,v in enumerate(z)])
    return dict(untrained=get(h),trained=get(b[:,0]),iid=get(b[:,1]))

def freeze(base,p,folder):
    blocks=dict(subject(base,'Tava',p))
    assert sorted(blocks)==[1,2,3,4]
    a=[blocks[1],blocks[2]];z={}
    z['pause_y']=np.concatenate([v['y'][:-1] for v in a])
    m=train(np.concatenate([v['pause'] for v in a]),z['pause_y'],4)
    save_model(z,'pause_',m)
    for d in [3,4]:
        c=blocks[d]['pause'];s=m.predict(c)-.5*np.diag(m.G)
        z[f'd{d}_donor']=normalize(m.a*s)
    for k in [4,3]:
        labels=np.array([v['y'][v['y']<k] for v in a])
        z[f'k{k}_train']=labels
        freq=1+np.eye(k)[labels].sum(axis=0)
        z[f'k{k}_position']=normalize(np.log(freq))
        for name in ['task','pre']:
            f=f'k{k}_{name}_'
            c=np.concatenate([v[name][v['y']<k] for v in a])
            m=train(c,labels.ravel(),k)
            save_model(z,f,m)
            for d in [3,4]:
                tag=f'd{d}_'+f
                # For projected protocols this is the trial stream supplied
                # by the archive. Membership is required, class ID is not.
                c=blocks[d][name][blocks[d]['y']<k]
                r=m.predict(c)
                z[tag+'score']=r
                q=alternatives(r,m.G,m.a)
                z.update({tag+label:q[label] for label in ['previous','previous_prefix','cal','cal_prefix','cal_shifted','past','exact','raw']})
                sl=m.a*(r-.5*np.diag(m.G))
                for lag in [0,1]:
                    z.update({tag+f'phase{lag}_'+key:v for key,v in phase(c,sl,k,lag).items()})
    for d in [3,4]:
        z[f'd{d}_y']=blocks[d]['y'];z[f'd{d}_cue']=blocks[d]['cue']
    return dict(person=p,**write(folder,f'arm-{p:02}',z))

def fit(job):return freeze(*job)

def mean(d):return {k:np.mean(v) for k,v in d.items()}

def evaluate(folder):
    levels=[];contrasts=[];phase_rows=[];donor=[]
    for rec in pd.read_csv(folder/'receipts.csv').itertuples():
        p=rec.person;f=folder/rec.file
        assert sha(f)==rec.sha256
        with np.load(f) as a:z={k:a[k] for k in a.files}
        for d in [3,4]:
            y=z[f'd{d}_y'];lp=z[f'd{d}_donor']
            donor.append(dict(person=p,day=d,**mean(outcomes(y[:-1],lp))))
            for k in [4,3]:
                t=y[y<k];A=eligible(t,k)
                control=dict(position=z[f'k{k}_position'],exclude=exclude(lp,k)[y<k],
                             uniform=np.full((len(t),k),-np.log(k)))
                for name in ['task','pre']:
                    tag=f'd{d}_k{k}_{name}_'
                    study=dict(person=p,day=d,k=k,signal=name)
                    candidates=['previous','previous_prefix','cal','cal_prefix','cal_shifted','past','exact','raw']
                    q={label:z[tag+label] for label in candidates}
                    q.update(control)
                    for label,a in q.items():
                        levels.append(dict(**study,method=label,n=len(t),**mean(metrics(t,a,A))))
                    for l,r in [('previous','previous_prefix'),('cal','cal_prefix'),
                              ('cal_shifted','cal_prefix'),('uniform','past'),('uniform','exclude')]:
                        value=differences(t,q[l],q[r],A)
                        contrasts.append(dict(**study,base=l,method=r,n=len(t),**mean(value)))
                    for lag in [0,1]:
                        phase_rows.append(dict(**study,lag=lag,**{m:z[tag+f'phase{lag}_'+m].item()
                                                       for m in ['untrained','trained','iid']}))
    for key,rows in dict(levels=levels,contrasts=contrasts,phase=phase_rows,donor=donor).items():
        pd.DataFrame(rows).to_csv(folder/(key+'.csv'),index=False)

def summarize(folder,dest):
    dest.mkdir(exist_ok=True,parents=True)
    for typ,keys in [('levels',['k','signal','method']),('phase',['k','signal','lag']),
                     ('donor',[]),('contrasts',['k','signal','base','method'])]:
        t=pd.read_csv(folder/(typ+'.csv'))
        cols=[v for v in t if v not in keys+['person','day','n']]
        if keys:
            s=t.groupby(keys)[cols].mean()
            if 'n' in t:s['trials']=t.groupby(keys).n.sum()
        else:s=t.groupby('day')[cols].mean()
        s.to_csv(dest/(typ+'.csv'))
    tests=[];sensitivity=[]
    for (k,name,l,r),h in t.groupby(keys):
        for field in cols:
            primary=(name=='task' and r=='previous_prefix' and field in ['mass','choice','total'])
            row=dict(k=k,signal=name,base=l,method=r,term=field,primary=primary)
            x=h.groupby('person')[field].mean()
            tests.append(dict(**row,**describe(x)))
            if primary:
                m=x.groupby([1 if j==7 else j for j in x.index]).mean()
                rem=h[~((h.day==4)&h.person.isin([1,7]))]
                for kind,a in [('common',m),('without_shared',rem.groupby('person')[field].mean()),
                               ('third',h[h.day==3][field]),('fourth',h[h.day==4][field])]:
                    sensitivity.append(dict(**row,scope=kind,**describe(a)))
    q=pd.DataFrame(tests);p=q.primary;assert p.sum()==6
    q.loc[p,'holm']=holm(q.p.fillna(q.sign_p)[p])
    q.loc[p,'sign_holm']=holm(q.sign_p[p])
    q.to_csv(dest/'effects.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(dest/'sensitivity.csv',index=False)
    print(q[p][['k','term','estimate','lo','hi','positive','negative','holm','sign_holm']].round(6).to_string(index=False))
    v=pd.read_csv(dest/'levels.csv')
    print(v[v.signal=='task'].pivot(index='method',columns='k',values=['accuracy','choice_accuracy','total']).round(4).to_string())

def run(base,folder,dest):
    folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(3) as ex:
        rec=list(ex.map(fit,[(base,p,folder) for p in range(1,13)]))
    pd.DataFrame(rec).to_csv(folder/'receipts.csv',index=False)
    evaluate(folder)
    summarize(folder,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
