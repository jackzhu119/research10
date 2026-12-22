"""S166: true contiguous holdouts at long intervals with separate artifact probes."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from sklearn.covariance import LedoitWolf
from translation import train,slope
from prospective_pairs import sequential
from tava_replay import subject,save_model,phase
from external_signals import write
from choice_score import differences
from multisite_source import sha
from stats_common import holm,describe
from quota import outcomes

def views(v,lo,hi):
    """No lagged pair from the other half. Last donor linked to next in view only."""
    if hi-lo<10 or lo%2 or hi%2:raise ValueError
    out={'y':v['y'][lo:hi],'cue':v['cue'][lo:hi]}
    for tag in ['','aux_']:
        for name in ['task','late','pre']:out[tag+name]=v[tag+name][lo:hi]
        out[tag+'last']=v[tag+'pre'][lo+1:hi]
        out[tag+'pause']=v[tag+'pause'][lo:hi-1]
    assert len(out['last'])==len(out['pause'])==len(out['y'])-1
    return out

def split(base,key,p):
    d=dict(subject(base,key,p))
    if key=='ShinA':
        assert list(d)==[0,2,4] and all(len(b['y'])==20 for b in d.values())
        return [views(d[k],0,20) for k in [0,2]],views(d[4],0,20)
    assert key=='Vagaja' and list(d)==[1] and len(d[1]['y'])==40
    assert d[1]['cue'][20]-d[1]['cue'][19]>13*d[1]['fs']
    return [views(d[1],0,20)],views(d[1],20,40)

def aux_fit(x,y):
    scale=x.std(0);scale[scale==0]=1
    x=x/scale
    centers=np.stack([x[y==c].mean(0) for c in range(2)])
    cov=LedoitWolf(assume_centered=True).fit(x-centers[y])
    w=(centers-centers.mean(0))@cov.precision_
    return w/scale,centers.mean(0)*scale,w@(centers-centers.mean(0)).T

def control(x,y,z):
    pred=np.zeros((len(y),2))
    for split in np.array_split(np.unique(np.arange(len(y))//2),5):
        i=np.isin(np.arange(len(y))//2,split)
        w,c,g=aux_fit(x[~i],y[~i])
        pred[i]=(x[i]-c)@w.T-.5*g.diagonal()
    a=slope(pred,y)
    w,c,g=aux_fit(x,y)
    return a*(z-c)@w.T,a*g,dict(w=w,center=c,G=g,scale=a,held=pred)

def freeze(args):
    base,key,p,folder=args
    inputs,test=split(base,key,p)
    out=dict(labels_train=np.stack([u['y'] for u in inputs]),cue_train=np.stack([u['cue'] for u in inputs]))
    for name in ['task','late','pre','pause','last']:
        donor=name in ['pause','last']
        y=np.concatenate([b['y'][:-1] if donor else b['y'] for b in inputs])
        for prefix in ['','aux_']:
            k=prefix+name
            train_x=np.concatenate([u[k] for u in inputs]);x=test[k]
            if prefix:
                r,g,v=control(train_x,y,x)
                out.update({k+'_'+q:t for q,t in v.items()})
            else:
                m=train(train_x,y,2)
                save_model(out,k+'_',m)
                r=m.a*m.predict(x);g=m.a*m.G
                for offset in range(2):
                    ph=phase(x,r-.5*g.diagonal(),2,offset)
                    for what,value in ph.items():out[k+f'_phase{offset}_'+what]=value
            options=sequential(r,g,np.arange(len(x)))
            out[k+'_scaled']=r
            for q,t in options.items():
                if not donor or q in ('unary','standard'):out[k+'_'+q]=t
    out.update(y=test['y'],cue=test['cue'])
    return dict(study=key,person=p,**write(folder,f'{key}-{p:02}',out))

def mean(y,p,idx):
    return dict(n=idx.sum(),**{k:v[idx].mean() for k,v in outcomes(y,p).items()})

def scoring(folder):
    levels=[];pairs=[];phases=[]
    for rec in pd.read_csv(folder/'receipts.csv').itertuples():
        f=folder/rec.file;assert sha(f)==rec.sha256
        with np.load(f) as v:z={k:v[k] for k in v.files}
        y=z['y']
        assert len(y)==20 and np.all(y[::2]!=y[1::2])
        for name in ['task','late','pre','pause','last']:
            donor=name in ('pause','last')
            for prefix in ['','aux_']:
                k=prefix+name;row=dict(study=rec.study,person=rec.person,signal=name,modality='aux' if prefix else 'eeg')
                if not prefix:
                    for j in range(2):
                        phases.append(dict(**row,lag=j,**{q:z[k+f'_phase{j}_'+q].item() for q in ['trained','iid','untrained']}))
                opts=['unary','standard'] if donor else ['unary','standard','timed','wrong','history']
                for opt in opts:
                    s=z[k+'_'+opt];slot=np.arange(len(s))
                    if donor:
                        for target,labels,lp in [('old',y[:-1],s),('next',y[1:],s[:,::-1])]:
                            for scope,i in [('all',slot>=0),('paired',slot%2==0),('shifted',slot%2==1)]:
                                levels.append(dict(**row,target=target,method=opt,scope=scope,**mean(labels,lp,i)))
                    else:
                        for scope,i in [('all',slot>=0),('first',slot%2==0),('second',slot%2==1)]:
                            levels.append(dict(**row,target='current',method=opt,scope=scope,**mean(y,s,i)))
                if not donor:
                    u=differences(y,z[k+'_unary'],z[k+'_timed'])
                    np.testing.assert_allclose(u['choice'],0.,atol=1.e-11)
                    pairs.append(dict(**row,**{m:t.mean() for m,t in u.items()}))
    for name,table in [('levels',levels),('phase',phases),('choice',pairs)]:
        pd.DataFrame(table).to_csv(folder/(name+'.csv'),index=False)

def report(folder,dest):
    dest.mkdir(exist_ok=True,parents=True)
    for tab,extra in [('phase',['lag']),('choice',[]),('levels',['target','scope','method'])]:
        t=pd.read_csv(folder/(tab+'.csv'))
        keys=['study','signal','modality']+extra
        w=t.drop(columns='person').groupby(keys).mean()
        w['people']=t.groupby(keys).size()
        if tab=='levels':w['n']=t.groupby(keys).n.sum()
        w.to_csv(dest/(tab+'.csv'))
    checks=[]
    for (key,name,mode),v in t.groupby(['study','signal','modality']):
        def vector(method,field='accuracy',target='current',scope='all'):
            a=v[(v.method==method)&(v.target==target)&(v.scope==scope)].set_index('person')[field]
            assert a.index.is_unique and len(a)==(29 if key=='ShinA' else 26)
            return a
        if name in ['pause','last']:
            diffs=[('old',vector('unary',target='old')-50,True),
                   ('paired',vector('unary',target='next',scope='paired')-50,False),
                   ('shifted',vector('unary',target='next',scope='shifted')-50,False)]
        else:
            diffs=[('unary',vector('unary')-50,name=='task'),
              ('log_gain',vector('timed','log_score')-vector('unary','log_score'),name=='task'),
              ('gain',vector('timed')-vector('unary'),False),
              ('wrong',vector('timed')-vector('wrong'),False)]
        for effect,x,primary in diffs:
            checks.append(dict(study=key,signal=name,modality=mode,effect=effect,primary=primary and mode=='eeg',**describe(x)))
    q=pd.DataFrame(checks);p=q.primary;assert p.sum()==8
    q.loc[p,'holm']=holm(q.p.fillna(q.sign_p)[p]);q.loc[p,'sign_holm']=holm(q.sign_p[p])
    q.to_csv(dest/'effects.csv',index=False)
    print(q[p][['study','signal','effect','estimate','lo','hi','positive','negative','holm','sign_holm']].round(5).to_string(index=False))
    u=t[(t.scope=='all')&(t.method.isin(['unary','timed']))&(t.target!='next')]
    print(u.groupby(['study','signal','modality','method']).accuracy.mean().unstack([2,3]).round(3).to_string())

def run(base,folder,dest):
    folder.mkdir(exist_ok=True,parents=True)
    a=[(base,k,int(p),folder) for k in ['ShinA','Vagaja'] for p in pd.read_csv(base/(k+'Inputs')/'receipts.csv').person.unique()]
    with ProcessPoolExecutor(3) as ex:res=list(ex.map(freeze,a))
    pd.DataFrame(res).to_csv(folder/'receipts.csv',index=False)
    scoring(folder);report(folder,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
