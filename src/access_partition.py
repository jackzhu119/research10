"""S410. Partition fixed cross-person logit dependence into time-even and time-odd terms."""
import sys
import numpy as np
import pandas as pd
from first_order import BASE,LCD,tab
from held_appliance import pool
from transfer_panel import INPUT,OUT as SCORES,lag
from appliance_eeg import center,hit,bits,fit_logit,idx,interval
from noise_pretraining import weights,newton
from antisymmetric_lag import split

OUT=BASE/'s410out'


def parameters(name):
    fr,people,y,fold=pool(name)
    E=lag(name,'real')['empirical']
    k=fr[0].k
    params={}
    for i in range(5):
        ix=fold!=i
        stack=np.full((len(y),k),np.nan)
        for j in range(5):
            if j==i:continue
            label='g'+str(min(i,j))+str(max(i,j))
            with np.load(INPUT/(name+'-real-'+label+'.npz'))as z:
                q=z['held_indices'];valid=fold[q]==j
                stack[q[valid]]=z['held'][valid]
        assert np.isnan(stack[~ix]).all()
        a=center(stack[ix])
        s=np.sqrt((a*a).mean())
        eeg=a[...,None]/s
        w,_=weights(k)
        for kind in ('frozen','empirical'):
            x=E[ix]
            if kind=='frozen':x=(x@w)[...,None]
            scale=np.sqrt(np.mean(x**2,axis=(0,1)))
            h=(fit_logit if kind=='frozen'else newton)(np.concatenate([eeg,x/scale],2),y[ix])
            B=h[1:]/scale
            if kind=='frozen':B=B*w
            params[kind,i]=np.r_[h[0]/s,B]
    return params


def values(logits,y):
    return dict(accuracy=hit(logits,y),bits_utility=-bits(logits,y))


def score(name,transport=False):
    OUT.mkdir(exist_ok=True)
    frames,p,y,fold=pool(name)
    params=parameters(name)
    rows=[]
    np.savez(OUT/(name+'_params.npz'),**{t+str(i):a for (t,i),a in params.items()})
    for view in ['real','clock','disjoint']:
        with np.load(SCORES/('group-'+name+'-real-'+view+'.npz'))as source:sv=dict(source)
        F=lag(name,view)['empirical']
        corrected=None
        if transport and view in ('real','clock'):
            with np.load(BASE/'s409derived'/(name+'_'+view+'.npz'))as a:
                corrected=a['X'];valid=a['valid'].astype(bool)
            assert len(valid)==len(y)
        for kind in ('frozen','empirical'):
            A=np.stack([params[kind,i]for i in fold])
            E=center(sv['svm'])*A[:,0:1]
            q,w=split(A[:,1:])
            assert np.allclose(E,sv['remove_'+kind],rtol=1e-6,atol=1e-6)
            o=np.einsum('bkd,bd->bk',F,q)
            e=np.einsum('bkd,bd->bk',F,w)
            assert np.allclose(E+o+e,sv['joint_'+kind],rtol=1.e-6,atol=1.e-6)
            score=dict(eeg=E,odd=E+o,even=E+e,both=E+o+e,reverse=E-o+e,only_odd=o,only_even=e)
            if corrected is not None:
                score['transported_lag']=E+np.einsum('bkd,bd->bk',np.nan_to_num(corrected),q+w)
                score['paired_joint']=score['both'];score['paired_eeg']=score['eeg']
            for stat in ['accuracy','bits_utility']:
                v={m:values(h,y)[stat]for m,h in score.items()}
                v['odd_gain']=.5*((v['odd']-v['eeg'])+(v['both']-v['even']))
                v['even_gain']=.5*((v['even']-v['eeg'])+(v['both']-v['odd']))
                v['overall_gain']=v['both']-v['eeg']
                assert np.allclose(v['odd_gain']+v['even_gain'],v['overall_gain'])
                v['odd_ablation']=v['both']-v['even']
                v['even_ablation']=v['both']-v['odd']
                if corrected is not None:
                    v['change_after']=v['transported_lag']-v['both']
                    v['residual_gain']=v['transported_lag']-v['eeg']
                    for tag in ('change_after','transported_lag','residual_gain','paired_joint','paired_eeg'):
                        v[tag]=np.where(valid,v[tag],np.nan)
                z=pd.DataFrame(v)
                z['family']=[f.g for f in frames];z['person']=p;z['view']=view
                z['kind']=kind;z['stat']=stat
                z['id']=np.arange(len(p))
                rows.append(z)
    d=pd.concat(rows,ignore_index=True)
    d.to_csv(OUT/(name+'.csv'),index=False)
    print(name,d.query("stat=='accuracy' and kind=='empirical'").groupby('view')[
       ['eeg','odd','even','both','reverse','odd_gain','even_gain']].mean().round(4).to_string(),flush=True)


def summary():
    d=pd.concat([pd.read_csv(OUT/(m+'.csv'))for m in ['LCD','BS']])
    keys=['family','person','view','kind','stat','id']
    result=[]
    for code in [*LCD,'BS','LCD']:
        z=d[d.family.isin(LCD) if code=='LCD' else d.family==code]
        for (view,kind,stat),q in z.groupby(['view','kind','stat']):
            u=q.groupby(['family','person'])
            for metric in [a for a in q if a not in keys]:
                m=u[metric].mean().dropna()
                if not len(m):continue
                result.append(dict(g=code,view=view,kind=kind,stat=stat,measure=metric,
                    blocks=q[metric].count(),people=len(m),**interval(m.to_numpy(),
                       idx(code,m.index.get_level_values('family'),seed=410))))
    tab(410,'effects',result)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='summary':summary()
        else:score(arg.rstrip('+'),arg.endswith('+'))
