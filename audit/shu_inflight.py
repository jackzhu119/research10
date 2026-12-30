"""S642. Known single loss inside the signal segment. No truth or intent input."""
import json,sys
from concurrent.futures import ProcessPoolExecutor
from math import gcd
import numpy as np,pandas as pd
from shu_archive import TS,RAW,sha,save,SITES,BASE,ROOT,tab
from shu_extract import physical
from shu_predict import load_head,Replay,read,seal as previous_seal,keys,aggregate
from surviving_trial import Trial
from mi_replay import epochs,rest,pack

OUT=BASE/'s642stream'
SCORED=BASE/'s642compare'


def source(k):
    u=json.loads((TS/'meta'/(k+'.json')).read_text())
    f=RAW/(k+'.npz')
    assert sha(f)==u['digital']
    with np.load(f,allow_pickle=False)as z:
        assert list(z['sites'])==SITES
        # The test harness owns the recording. Only the channel subsets
        # passed via Trial.push are observable to the streaming estimator.
        r=physical(z['rest'][:1],z['scale'],z['zero'])[0]
        task=physical(z['data'][:,:,:3000],z['scale'],z['zero'])
    q=rest(r,SITES,1000)
    assert task.shape==(u['n'],7,3000)
    return q,task


def simulate(job):
    k,index=job
    q,x=source(k)
    h=load_head(7)
    m=Replay.prepare(h,q,rest_ready=True)
    personal=m.bias.size+pack(m.q).size+m.offset.size
    assert personal==61
    n=len(x)
    assert gcd(347,3000)==1
    first=(347*(index+np.arange(n))+int(k[1])*511)%3000
    fx=(first[None,:]+113*np.arange(7)[:,None])%3000
    errors=[];cal=[];mem=[]
    for j,site in enumerate(SITES):
        names=[v for v in SITES if v!=site]
        six=np.delete(x,j,axis=1)
        state=[];memory=[]
        for u,t in enumerate(fx[j]):
            inst=Trial(1000)
            t=int(t)
            if t:inst.push(x[u,:,:t],SITES,0)
            inst.lose(site)
            inst.push(six[u,:,t:],names,t)
            assert inst.tick==3000 and inst.readout_samples==200 and inst.lost==site
            state.append(inst.covariance())
            memory.append(inst.numeric_bytes)
        z=np.stack(state)
        # Reference from the physically reduced waveform on every seventeenth trial.
        # No projection of the intact task covariance is used by the stream.
        ref=epochs(six[::17],names,1000,names)
        errors.append(np.abs(z[::17]-ref).max())
        cal.append(m.activate(site).predict(z))
        mem.append(max(memory))
        assert len(set(memory))==1
    assert max(errors)<1.e-10 and set(mem)=={1104}
    save(OUT/(k+'.npz'),fault=fx,stream=np.stack(cal),wave_check=np.array(errors),
         samples=np.array(len(x[::17])*7),state_bytes=np.max(mem),personal=personal)
    return k


def run(g,lo,hi,workers):
    num=0;work=[]
    for k in keys(g):
        i=int(k.split('-')[1])
        if i>hi:break
        u=json.loads((TS/'meta'/(k+'.json')).read_text())
        assert u['key']==k
        if i>=lo:work.append((k,num))
        num+=u['n']
    with ProcessPoolExecutor(workers)as pool:
        for j,k in enumerate(pool.map(simulate,work)):
            if j%6==0:print(j+1,k,flush=True)
    assert len(work)==(hi-lo+1)*3
    print('complete',g,lo,hi,flush=True)


def seal(write=False):
    t=[dict(panel=g,**aggregate([OUT/(k+'.npz')for k in keys(g)]))for g in (2,3)]
    if write:tab(642,'seal',t)
    else:assert t==pd.read_csv(ROOT/'results/S642/seal.csv').to_dict(orient='records')


def compare():
    seal();previous_seal()
    logs=[];summary=[];by_site=[]
    for g in (2,3):
        for subset in ('held','pilot'):
            vals=[];tests=[];rows=[]
            for k in keys(g):
                if (subset=='pilot')!=(k.split('-')[1]=='001'):continue
                ref=read(k)['own']
                with np.load(OUT/(k+'.npz'),allow_pickle=False)as z:
                    f=z['fault'];a=z['stream']
                    b=z['wave_check'];v=z['samples'].item()
                    assert z['personal']==61 and z['state_bytes']==1104
                assert f.shape==a.shape==ref.shape and np.isfinite(a).all()
                err=np.abs(a-ref)
                change=(a>0)!=(ref>0)
                logs.append(dict(key=k,records=1,n=a.size,max_error=err.max(),
                     check_subset=v,covariance_error=b.max(),changed=change.sum()))
                vals.append(np.stack([f,err,change.astype(float)]))
                rows.append(v);tests.append(b.max())
            t,errors,changes=np.concatenate(vals,axis=2)
            assert t.shape[0]==7
            base=dict(panel=g,group=subset,files=len(vals),people=len(vals)//3,trials=t.shape[1])
            for j,site in enumerate(SITES):
                by_site.append(dict(**base,site=site,distinct=len(np.unique(t[j])),
                    max_error=errors[j].max(),changed=int(changes[j].sum())))
            for when,ok in [('all',t>=0),('before',t<2000),('during',t>=2000)]:
                r=dict(**base,interval=when,tests=int(ok.sum()),distinct=len(np.unique(t[ok])),
                       mean_error=errors[ok].mean(),max_error=errors[ok].max(),
                       changed=int(changes[ok].sum()),state_bytes=1104,personal=61)
                if when=='all':r.update(direct_checks=sum(rows),max_covariance_error=max(tests))
                summary.append(r)
    SCORED.mkdir(exist_ok=True)
    pd.DataFrame(logs).to_csv(SCORED/'records.csv',index=False)
    tab(642,'replay',summary);tab(642,'sites',by_site)
    print(pd.DataFrame(summary).query('interval=="all"').to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='run':run(*map(int,sys.argv[2:]))
    elif sys.argv[1]=='seal':seal(True)
    elif sys.argv[1]=='score':compare()
    elif sys.argv[1]=='pilot':print(simulate(('C2-001-1',0)))
