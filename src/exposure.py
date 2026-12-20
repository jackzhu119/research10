"""S13. Separate exposure, directional excess and local time structure."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from endpoints import R,stieger,forenzo,edges
from stats_common import holm,describe

def projection(d,extra=None,lag=1,return_data=False):
    d=d.sort_values(R+['slot']).reset_index(drop=True).copy()
    off=(d.U!=0)&(d.U.le(2)!=d.Y.le(2))
    d['W']=np.where(off,np.where(d.U.isin([1,3]),1,-1),0)
    d['axis']=np.where(d.Y<=2,'y','x')
    d['parity']=d.slot%2
    d['half']=(d.slot>12).astype(int)
    d['prior']=d.groupby(R).Y.shift().fillna(0)
    group=R+['Y']+([extra] if extra else [])
    g=d[off].groupby(group)
    d['pool']=g.ngroup()
    d['n']=g.W.transform('size')
    d['mu']=g.W.transform('mean')
    mask=d.groupby(R).slot.shift(lag).notna()&d.axis.eq(d.axis.shift(lag))
    for k in range(lag):mask &= d.continuous.shift(k,fill_value=False)
    j=np.flatnonzero(mask);i=j-lag
    z=d.loc[i,R+['axis','slot']].reset_index(drop=True)
    w=d.W.to_numpy()
    z['joint']=w[i]*w[j]!=0
    z['switch']=d.Y.values[i]!=d.Y.values[j]
    same=d.pool.values[i]==d.pool.values[j]
    n=d.n.values[i];pred=d.mu.values[i]*d.mu.values[j]
    pred[same]=(n[same]*pred[same]-1)/(n[same]-1)
    pred=np.nan_to_num(pred,nan=0.)
    z['possible']=(np.abs(pred)<1-1e-12)&z.joint
    z['effect']=(w[i]*w[j]-pred)*100
    if return_data:return z,d,i,j,pred
    return z

def shuffle(d,draws=20000):
    z,a,i,j,ref=projection(d,return_data=True)
    rng=np.random.default_rng(12202026)
    # Same whole-run strata as above. Ignore positions that cannot vary.
    variable=a[(a.W!=0)&(a.mu.abs()<1)].copy()
    groups=[v.index.values for _,v in variable.groupby('pool')]
    grid={}
    for idx in groups:grid.setdefault(len(idx),[]).append(idx)
    ns={k:np.array(v) for k,v in grid.items()}
    value=a.W.values.astype(np.int8)
    weight=1/z.groupby('person').person.transform('size').to_numpy()/z.person.nunique()
    observed=np.dot(z.effect.to_numpy(),weight)
    valid=z.possible.to_numpy()
    assert np.allclose(z.effect[~valid],0)
    i=i[valid];j=j[valid];reference=np.dot(ref[valid],weight[valid])
    sim=[]
    for start in range(0,draws,100):
        n=min(draws-start,100)
        mat=np.tile(value,(n,1))
        for k,idx in ns.items():
            shuffled=rng.permuted(np.broadcast_to(value[idx],(n,*idx.shape)),axis=2)
            mat[:,idx]=shuffled
        sim.extend(((mat[:,i]*mat[:,j])@weight[valid]-reference)*100)
    sim=np.array(sim)
    return dict(K=observed,variable_pools=len(groups),draws=draws,null_mean=sim.mean(),null_sd=sim.std(ddof=1),
                p=(1+(np.abs(sim)>=abs(observed)).sum())/(draws+1))

def split_roles(e,out):
    f=e[(e.cohort=='Forenzo')&(e.role!='other')]
    a=f.groupby(['person','axis','role'])[['joint','K_fixed','K','possible']].mean()
    assert len(a)==100
    rows=[];pvals=[]
    for axis in ['both','x','y']:
        x=a.groupby(['person','role']).mean() if axis=='both' else a.xs(axis,level='axis').copy()
        for col in ['joint','possible']:
            for role in ['MI','OSA']:
                frac=x[col].xs(role,level='role')
                rows.append(dict(axis=axis,metric=role+'_'+col+'_pct',**describe(frac*100)))
        x['conditional']=100*x.K_fixed/x.joint.replace(0,np.nan)
        x['variable_only']=100*x.K_fixed/x.possible.replace(0,np.nan)
        for s in ['MI','OSA']:
            y=x.xs(s,level='role')
            rows.append(dict(axis=axis,metric=s+'_conditional',**describe(y.conditional.dropna())))
        def diff(k):
            a=x[k].unstack()
            return a.MI-a.OSA
        def avg(k):return x[k].unstack().mean(axis=1,skipna=False)
        parts={'delta_K':100*diff('K'),'delta_fixed':100*diff('K_fixed'),
               'delta_q_pct':100*diff('joint'),'delta_e':diff('conditional'),
               'exposure_component':diff('joint')*avg('conditional'),
               'direction_component':avg('joint')*diff('conditional'),
               'other_component':100*(diff('K')-diff('K_fixed')),
               'delta_variable_only':diff('variable_only')}
        complete=parts['delta_e'].notna()
        assert np.allclose(parts['delta_fixed'][complete],(parts['direction_component']+parts['exposure_component'])[complete])
        for metric,v in parts.items():
            if v.notna().sum()>1:rows.append(dict(axis=axis,metric=metric,**describe(v.dropna())))
        if axis=='both':
            assert complete.all()
            pvals.extend([describe(parts[k])['p'] for k in ['delta_q_pct','delta_e']])
    s=pd.DataFrame(rows);s.to_csv(out/'decomposition.csv',index=False)
    print(s[s.axis=='both'][['metric','n','estimate','lo','hi']].round(4).to_string(index=False))
    return pvals

def main(seq,fpath,out,previous):
    out.mkdir(parents=True,exist_ok=True)
    f=forenzo(fpath,out)
    assert (out/'source.csv').read_bytes()==(previous/'source.csv').read_bytes()
    (out/'source.csv').unlink()
    s=stieger(seq)
    s=s[s.cohort=='Stieger_later']
    allrows=[];tests=[]
    for cohort,d in [('Stieger',s),('Forenzo',f)]:
        base=edges(d)
        checks=projection(d)
        np.testing.assert_allclose(checks.effect,base.K_fixed*100,atol=1e-12)
        base['possible']=checks.possible
        if cohort=='Forenzo':fe=base
        test=shuffle(d)
        tests.append(dict(name=cohort+'_K_fixed',**test))
        means=[]
        for l in range(1,7):
            z=projection(d,lag=l)
            p=z.groupby('person').effect.mean();means.append(p)
            allrows.append(dict(cohort=cohort,analysis='lag'+str(l),pairs=len(z),**describe(p)))
        allrows.append(dict(cohort=cohort,analysis='lag1_minus_456',pairs=None,**describe(means[0]-sum(means[3:])/3)))
        for extra in ['prior','half','parity','switch']:
            z=projection(d,extra=None if extra=='switch' else extra)
            if extra=='switch':z=z[z.switch]
            allrows.append(dict(cohort=cohort,analysis=extra,pairs=len(z),**describe(z.groupby('person').effect.mean())))
    p=split_roles(fe,out)
    tests.extend([dict(name=k,p=v) for k,v in zip(['role_q','role_e'],p)])
    a=pd.DataFrame(tests);a['holm']=holm(a.p)
    a.to_csv(out/'tests.csv',index=False)
    print(a.to_string(index=False))
    pd.DataFrame(allrows).to_csv(out/'controls.csv',index=False)
if __name__=='__main__':main(*map(Path,sys.argv[1:5]))
