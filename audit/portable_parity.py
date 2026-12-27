"""S470. Compare portable NumPy estimates to held choices from large pipeline."""
import sys
import numpy as np
import pandas as pd
from first_order import BASE,LCD,blocks,load_records,tab
from appliance_eeg import collect
from common_commands import OUT as REF
from command_traces import load,TAGS
from display_conventional import records
from relative_times import OFFSETS
from observer_specificity import OUT as PAIRS
from bci_audit import project,trace,hidden,top,scorecheck,replay
from rotation_decomposition import save

def original(tag,a):
    if tag in ['PC','VR']:
        ip=np.random.default_rng([462,1 if tag=='PC'else 2]).random((len(a.y),60)).argsort(1)
        i=0
        for p,x,t,c,answer in records(tag):
            for j,u in enumerate(t):
                ix=ip[i]
                assert int(a.people[i].rsplit('_',1)[1])==p
                s=c[j,ix]
                R=(s[:,None]==np.arange(36)//6)|(s[:,None]==6+np.arange(36)%6)
                assert np.array_equal(R,a.membership[i])and answer[j]==a.y[i]
                yield x[u[ix,None]+OFFSETS],u[ix]
                i+=1
    else:
        index=load_records(BASE/'s281')
        i=0
        for g in LCD if tag=='LCD'else ('BS',):
            wave=collect(g,['key','wave','order','cue','digits'],'s379features')
            look={f'{u.stream}-{u.number}':u for u in blocks(index,g,'Q')}
            for j,key in enumerate(wave.key):
                t=np.array(look[key].ticks)[wave.order[j]]
                R=np.eye(a.k)[wave.digits[j]-1]
                assert np.array_equal(R,a.membership[i])and a.y[i]==wave.cue[j]-1
                yield wave.wave[j,:,:,None],t
                i+=1

def portable(tag):
    a=load(tag)
    y=a.y
    n=len(y)
    raw=[];noise=[];ind=[]
    rng=np.random.default_rng(470)
    for i,(x,t)in enumerate(original(tag,a)):
        raw.append(trace(x))
        noise.append(trace(replay(t,*x.shape[1:],rng)))
        ind.append(trace(replay(t,*x.shape[1:],rng,same=False)))
    raw=np.stack(raw);noise=np.stack(noise);ind=np.stack(ind)
    assert len(raw)==n
    with np.load(REF/(tag+'.npz'))as f:
        np.testing.assert_array_equal(f['y'],y)
        z=f['schedule_real']
    rows=[]
    aux={}
    for j,(key,v)in enumerate([('empirical',raw),('white_clock',noise),('disjoint',ind),('stored',a.C[:,0])]):
        q=hidden(v,a.membership,y,a.people,a.fold)
        p=top(q);h=p[np.arange(n),y]
        d=np.abs(v-a.C[:,j%3])
        m=np.any(p!=top(z),axis=1).sum()
        macro=pd.Series(h).groupby(a.people).mean().mean()
        rows.append(dict(tag=tag,mode=key,n=n,people=len(set(a.people)),K=a.k,flashes=n*raw.shape[1],
             ties=(p.max(1)!=1).sum(),macro=macro,micro=h.mean(),hits=h.sum(),
             changed_vs_original=m,root_misses=np.count_nonzero(d[:,:,0]),
             lag_misses=np.count_nonzero(d[:,:,1]),score_diff_vs_original=np.max(abs(z-q))))
        aux[key]=q
    save(BASE/'s470out'/(tag+'.npz'),**aux,y=y,observed=raw,white_clock_nodes=noise,disjoint_nodes=ind)
    print(tag,pd.DataFrame(rows)[['mode','hits','changed_vs_original','root_misses','lag_misses']].to_string(index=False),flush=True)
    return rows

def endpoints():
    with np.load(PAIRS/'predictions.npz')as f:z=dict(f)
    cf=pd.read_csv(PAIRS/'weights.csv')
    Y=z['Y']==1
    S=z['code']
    R=(S[:,:,None]==(np.arange(36)//6))|(S[:,:,None]==6+np.arange(36)%6)
    out=[]
    for method in ('explicit','hidden'):
        w=cf[cf.method==method].set_index('group').loc[z['pair']]
        for i,name in enumerate(['designated','partner']):
            E=z['erp'][:,i]*w.erp.to_numpy()[:,None]
            V=z[method+'_only'][:,i]*w.timing.to_numpy()[:,None]
            np.testing.assert_allclose(E+V,z[method+'_joint'][:,i],atol=1e-11,rtol=0.)
            y=np.flatnonzero((R==Y[:,:,None]).all(1).ravel())%36
            assert len(y)==len(Y)
            r=scorecheck(E,V,R,y,z['pair'])
            for what in ('choice_neutral','event_neutral'):
                W=np.stack([project(v,c if what=='choice_neutral'else None)for v,c in zip(V,R)])
                q=np.einsum('bek,be->bk',R,W)
                err=np.max(q.max(1)-q.min(1))
                hypothesis=z[method+('_neutral' if what=='choice_neutral'else '_all_neutral')][:,i]
                delta=abs(E+W-hypothesis).max()
                change=r[what]['changed_auc']
                assert r[what]['changed_top']==0 and err<1e-9
                if what=='event_neutral':assert change==0
                np.testing.assert_allclose(E+W,hypothesis,atol=1e-9,rtol=0.)
                out.append(dict(model=method,stream=name,rule=what,n=len(V),changed_top=r[what]['changed_top'],
                    changed_auc=change,base_auc=r['baseline']['event_auc']['row_mean'],
                    after_auc=r[what]['event_auc']['row_mean'],max_choice_spread=err,
                    max_difference=delta,retained_sq_fraction=np.sum(W*W)/np.sum(V*V)))
    tab(470,'constraints',out)
    print(pd.DataFrame(out).round(6).to_string(index=False))

if __name__=='__main__':
    endpoints()
    rows=[]
    for tag in TAGS:rows.extend(portable(tag))
    tab(470,'real',rows)
