"""S686. Verify native package arrays against raw MATs before model fitting.
No changes to the package source, stimulus codes or signal processing.
"""
import sys
from collections import defaultdict
from importlib.metadata import version
import numpy as np,pandas as pd
from scipy.io import loadmat
from sklearn.model_selection import GroupKFold,StratifiedKFold
from moabb_source import (ROOT,BASE,tab,CACHE,SOURCE,NATIVE,PLAN,SETS,BLOB,ARMS,path,
         source,dataset,config,spec,ids,sessions,speaker,make_cv,sha)
from panel_native import segment,masks
from rotation_decomposition import save
from typing_packets import digest
from temporal_folds import contact,cut
from count_ledger import Ledger,pairs,rate
from prior_readout import forecast


def info():
    h=spec()
    pr='examples/paradigm_examples/plot_within_session_p300.py'
    a=[dict(package='MOABB example',version='v1.7.2',url='https://github.com/NeuroTechX/moabb/blob/v1.7.2/'+pr,
         blob=BLOB,sha256=h)]
    for k in ['moabb','mne','pyriemann','numpy','scikit-learn','scipy','pandas']:
        a.append(dict(package=k,version=version(k)))
    tab(686,'sources',a)
    # Optional: copies obtained by provider auto-discovery in four loader probes.
    extra=[]
    for p in (CACHE/'NEMAR').glob('*/sourcedata/*.mat'):
        z=list(BASE.glob('panel-*/'+p.name))
        assert len(z)==1 and sha(z[0])==sha(p)
        extra.append(dict(source=p.parents[1].name,files=1,bytes=p.stat().st_size,identical=1))
    if extra:tab(686,'mirror',pd.DataFrame(extra).groupby('source').sum().reset_index())


def read_source(g,i):
    d=loadmat(source(g,i),simplify_cells=True)
    if g=='003-2015':
        for b,w in enumerate(['train','test']):
            z=d['s'+str(i)][w]
            yield 0,str(b)+w,z[1:9].T,'Fz Cz P3 Pz P4 PO7 Oz PO8'.split(),z[9].astype(int),z[10].astype(int),None,15
    else:
        runs=d['data']
        for s,a in enumerate(runs if isinstance(runs,list)else[runs]):
            assert list(a['classes'])==['NonTarget','Target']
            yield s,'0',a['X'],list(a['channels']),a['y_stim'].astype(int),(a['y']==2).astype(int),a['trial'].astype(int)-1,10 if g=='008-2014'else 8


def verify_raw(g,i,d):
    a=d.get_data(subjects=[i])[i]
    assert list(a)==[str(j)for j in ids(g,i)]
    rows=defaultdict(list);errors=[];values=0
    for s,b,x,channels,c,y,trial,R in read_source(g,i):
        raw=a[str(s)][b]
        assert raw.info['sfreq']==256 and raw.ch_names[:-2]==channels
        z=raw.get_data()
        assert z[:-2].T.shape==x.shape and z.shape[1]==len(c)==len(y)
        err=np.max(abs(z[:-2].T*1.e6*(10 if g=='009-2014'else 1)-x))
        assert err<1e-8
        errors.append(err);values+=x.size
        ticks,codes=segment(c,trial,R)
        n=int(c.max());k=2 if n==12 else 1
        assert n in (12,36)
        np.testing.assert_array_equal(z[-1,ticks],codes+3)
        np.testing.assert_array_equal(z[-2,ticks],1+y[ticks])
        table=masks(codes.ravel(),n).reshape(*ticks.shape,36)
        assert (table.reshape(-1,n,36).sum(1)==k).all()
        hit=(table==y[ticks,None]).all(1)
        assert (hit.sum(1)==1).all()
        rows[s].append(dict(run=np.full(ticks.size,b),tick=ticks.ravel(),y=y[ticks].ravel(),
                code=codes.ravel(),target=np.argmax(hit,axis=1),R=R,n=n,k=k))
    return rows,max(errors),values


def package(g,i):
    from moabb.paradigms import P300
    d=dataset(g,[i]);p=P300(resample=128)
    native,err,values=verify_raw(g,i,d)
    x,y,meta=p.get_data(dataset=d,subjects=[i])
    epochs,y2,meta2=p.get_data(dataset=d,subjects=[i],return_epochs=True)
    np.testing.assert_array_equal(y,y2)
    assert meta[['subject','session','run']].equals(meta2[['subject','session','run']])
    assert epochs.info['sfreq']==128
    np.testing.assert_allclose(epochs.get_data(copy=False)*1.e6,x,rtol=0,atol=1.e-10)
    assert set(y)=={'Target','NonTarget'}and np.isfinite(x).all()
    out=[]
    for s,t in native.items():
        data={k:np.concatenate([v[k]for v in t])for k in ['run','tick','y','code','target']}
        for k in ['R','n','k']:
            assert len(set(w[k]for w in t))==1
            data[k]=t[0][k]
        j=meta.session.to_numpy()==str(s)
        np.testing.assert_array_equal(meta.run.to_numpy()[j],data['run'])
        np.testing.assert_array_equal(y[j]=='Target',data['y'])
        np.testing.assert_array_equal(epochs.events[j,2],data['y']+1)
        for b in np.unique(data['run']):
            u=data['run']==b
            np.testing.assert_array_equal(np.diff(epochs.events[j,0][u]),np.diff(data['tick'][u]))
        np.testing.assert_array_equal(speaker(meta[j]),np.repeat(np.arange(len(data['target'])),data['n']*data['R']))
        width=round(256*(d.interval[1]-d.interval[0]))+1
        assert d.interval[0]==0
        save(path(NATIVE,g,i,s),**data,width=width,x=x[j])
        out.append(dict(dataset=g,mode=data['n'],people=int(s==0),sessions=1,runs=len(t),
                    commands=len(data['target']),events=sum(j),targets=data['y'].sum(),drops=0,rate=128,
                    channels=x.shape[1],points=x.shape[2],width=width,source_values=values if not s else 0,
                    worst_raw=err))
    return out


def record(g,i,s):
    with np.load(path(NATIVE,g,i,s))as z:
        return {k:z[k].item()if z[k].ndim==0 else z[k]for k in z}


def partition(g,i,s,r):
    y=r['y'];n=r['n'];k=r['k'];R=r['R']
    entries=np.arange(len(y));command=entries//(n*R)
    meta=pd.DataFrame(dict(subject=i,session=str(s),run=r['run']))
    v={};audit=[]
    for arm in ARMS:
        # The same evaluation constructor used later for process().
        evaluator=make_cv(dataset(g,[i]),arm,'design'+g+str(i)+str(s)+arm)
        splitter=evaluator._create_splitter()
        a=list(splitter.split(np.where(y,'Target','NonTarget'),meta))
        if arm=='event':b=list(StratifiedKFold(5,shuffle=True,random_state=670).split(entries,y))
        else:b=list(GroupKFold(5,shuffle=True,random_state=670).split(entries,y,groups=command))
        f=np.full(len(y),-1,dtype=int)
        assert len(a)==len(b)==5
        for j,((u,w),(p,q))in enumerate(zip(a,b)):
            np.testing.assert_array_equal(u,p)
            np.testing.assert_array_equal(w,q)
            assert (f[q]==-1).all()
            f[q]=j
        assert f.min()==0
        counts=Ledger(y,f,entries//n,n,k)
        touch,edges=contact(r['run'],r['tick'],f,r['width'])
        nc,_=cut(f,n*R);nr,_=cut(f,n)
        t=r['code'].reshape(-1,n*R)
        total=known=unique=0
        query=np.zeros(len(y))
        for j,row in enumerate(t):
            table=masks(row,n)
            loc=np.flatnonzero(command==j)
            for b in np.unique(f[loc]):
                test=loc[f[loc]==b];train=loc[f[loc]!=b]
                # The held labels and key do not enter the observer.
                valid=(table[train-loc[0]]==y[train,None]).all(0)
                assert valid.any()
                z=table[test-loc[0]][:,valid].mean(1)
                query[test]=z
                certain=(z==0)|(z==1)
                assert (z[certain]==y[test][certain]).all()
                total+=len(test);known+=int(certain.sum())
                if sum(valid)==1:unique+=len(test)
        assert total==len(y)
        def auc(z):
            return np.mean([rate(pairs(y[f==j],z[f==j],np.zeros(sum(f==j),int)))for j in range(5)])
        forecast_auc=forecast(y,np.zeros(len(y)),n,k)['quota']if arm=='event'else .5
        if arm=='command':
            assert not nc and not nr and not counts.certain.any() and unique==known==0
            assert auc(query)==auc(counts.q)==.5
        audit.append(dict(dataset=g,mode=n,plan=arm,sessions=1,commands=len(t),events=len(y),
            split_commands=nc,split_cycles=nr,cross_contact=int((touch>0).sum()),edges=edges,forced=int(counts.certain.sum()),
            key_identified=unique,role_identified=known,quota_auroc=auc(counts.q),expected_quota=forecast_auc,
            table_auroc=auc(query),minimum_train=min(len(tr)for tr,_ in a),maximum_train=max(len(tr)for tr,_ in a)))
        v[arm]=f
    save(path(PLAN,g,i,s),**v)
    return audit


def seal(folder):
    return digest([path(folder,*v)for v in sessions()])


def confirm():
    d=pd.read_csv(ROOT/'results/S686/seal.csv').set_index('kind')
    for k,v in [('native',NATIVE),('partitions',PLAN)]:assert seal(v)==d.loc[k].to_dict()


def main(mode):
    config()
    if mode=='check':
        for g,i in [('009-2014',1),('003-2015',1),('003-2015',3),('008-2014',1)]:
            p=package(g,i)
            for s in ids(g,i):partition(g,i,s,record(g,i,s))
            print(g,i,sum(z['events']for z in p),flush=True)
        return
    a=[];b=[]
    info()
    for g,n in SETS.items():
        for i in range(1,n+1):
            a.extend(package(g,i))
            for s in ids(g,i):b.extend(partition(g,i,s,record(g,i,s)))
            print(g,i,flush=True)
    t=pd.DataFrame(a)
    tab(686,'source',t.groupby(['dataset','mode']).agg({k:'max'if k in ['rate','channels','points','width','worst_raw']else'sum'for k in t.columns[2:]}).reset_index())
    t=pd.DataFrame(b)
    cols={k:'mean'if k in ['quota_auroc','expected_quota','table_auroc']else'min'if k=='minimum_train'else'max'if k=='maximum_train'else'sum'for k in t.columns[3:]}
    tab(686,'design',t.groupby(['dataset','mode','plan']).agg(cols).reset_index())
    tab(686,'seal',[dict(kind=k,**seal(v))for k,v in [('native',NATIVE),('partitions',PLAN)]])
    confirm()


if __name__=='__main__':main(sys.argv[1])
