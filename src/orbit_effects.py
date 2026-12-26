"""S415. Full and cyclic randomization contrasts for the fixed real decision rule."""
import sys
import numpy as np
import pandas as pd
from first_order import BASE,LCD,tab
from held_appliance import pool
from orbit_nuisance import OUT
from appliance_eeg import hit,bits,idx,interval


def rows(name):
    frames,p,y,fold=pool(name)
    K=frames[0].k
    first=np.zeros(len(p),bool)
    first[np.unique(p,return_index=True)[1]]=True
    checks=[];rows=[]
    for path in sorted(OUT.glob(name+'-*.npz')):
        if 'spectrum'in path.name:continue
        _,mode,i,orth=path.stem.split('-');i=int(i);orth=int(orth)
        with np.load(path)as data:d=dict(data)
        q=d.pop('test')
        assert np.array_equal(np.flatnonzero(fold==i),q)
        c=d.pop('checks')
        n,r=d['rms'].shape
        if orth:
            assert len(c)==n
            m=dict(min_rank=c[:,0].min(),max_removed=c[:,1].max(),mean_removed=c[:,1].mean(),
                 max_inner=c[:,2].max(),max_energy_error=abs(d['rms']**2-2).max())
        else:m={}
        if mode=='spectral':
            with np.load(OUT/(name+'-spectrum-'+str(i)+'.npz'))as a:
                assert a['blocks']==len(p)-n
                m.update(spectral_error=a['max_error'].item(),train_people=a['individuals'].item())
        checks.append(dict(g=name,source=mode,projected=orth,fold=i,n=n,repeats=r,**m))
        z={'power':d.pop('rms')**2}
        for method,a in d.items():
            yq=np.repeat(y[q],r)
            z['hit_'+method]=hit(a.reshape(-1,K),yq).reshape(n,r)
            if method!='svm':z['loss_'+method]=bits(a.reshape(-1,K),yq).reshape(n,r)
        z['hit_net']=z['hit_joint']-z['hit_svm']
        for stat,h in z.items():
            v=pd.DataFrame(dict(family=[frames[j].g for j in q],person=p[q],index=q,mode=mode,
                projected=orth,stat=stat,first=first[q],aligned=h[:,0],orbit=h.mean(1),
                cyclic=h[:,:K].mean(1),nonidentity=h[:,1:].mean(1),difference=h[:,0]-h.mean(1),
                difference_excl=h[:,0]-h[:,1:].mean(1),cyclic_difference=h[:,0]-h[:,:K].mean(1)))
            if r>K:
                v['noncyclic']=h[:,K:].mean(1)
                v['cyclic_noncyclic_gap']=v.cyclic-v.noncyclic
            rows.append(v)
    assert len(checks)==(35 if name=='LCD'else 20)
    return pd.concat(rows,ignore_index=True),checks


def summary(names):
    result=[rows(g)for g in names]
    D=pd.concat([z[0]for z in result],ignore_index=True)
    tab(415,'checks',[d for _,checks in result for d in checks])
    out=[];interaction=[]
    for group in ([*LCD,'LCD']if 'LCD'in names else [])+(['BS']if 'BS'in names else []):
        h=D[D.family.isin(LCD)if group=='LCD'else D.family==group]
        for (mode,orth,stat),z in h.groupby(['mode','projected','stat']):
            assert len(z)==z['index'].nunique()
            info=dict(g=group,mode=mode,orthogonal=orth,metric=stat)
            for stage,v in [('all',z),('first',z[z['first']]),('remaining',z[~z['first']])]:
                if stage!='all'and stat not in ('hit_joint','hit_svm','hit_net'):continue
                keys=['aligned','orbit','cyclic','nonidentity','difference','difference_excl','cyclic_difference']
                if group!='BS':keys+=['noncyclic','cyclic_noncyclic_gap']
                m=v.groupby(['family','person'])[keys].mean()
                ii=idx(group,m.index.get_level_values('family'),seed=415)
                res=dict(**info,subset=stage,people=len(m),blocks=len(v))
                for k in keys:
                    r=interval(m[k].to_numpy(),ii)
                    res[k]=r['estimate'];res[k+'_low']=r['ci025'];res[k+'_high']=r['ci975']
                out.append(res)
        for (stat,orth),u in h.groupby(['stat','projected']):
            m=u.pivot_table(index=['family','person'],values='difference',columns='mode')
            for key in m:
                if key=='independent':continue
                v=(m[key]-m['independent']).to_numpy()
                interaction.append(dict(g=group,metric=stat,orthogonal=orth,mode=key,people=len(v),
                      **interval(v,idx(group,m.index.get_level_values('family'),seed=415))))
    tab(415,'effects',out)
    tab(415,'versus_iid',interaction)
    print(pd.DataFrame(out).query("g in ['LCD','BS'] and metric=='hit_joint' and subset=='all'").round(5)[
        ['g','mode','orthogonal','aligned','orbit','difference','difference_low','difference_high','cyclic_difference']].to_string(index=False))


if __name__=='__main__':summary(sys.argv[1:])
