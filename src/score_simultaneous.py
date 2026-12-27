"""Score and independently replay the simultaneous challenge panels."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from simultaneous_design import OUT,fingerprint
from simultaneous import expected,empirical
from appliance_eeg import interval,idx
from composition_scores import sign_test
from script_transfer import adjust

MEASURES=['direct','eeg','joint']


def assess(job):
    n,fil,frame=job
    rows=[]
    with np.load(OUT[n]/'inputs'/f'{fil:03d}.npz')as z:
        v=z['ix'];y=z['target'];wave=z['wave'];beta=z['beta'].item()
        graphs={k:z[k]for k in ('whole','shared','independent','permuted')if k in z}
        for r in frame:
            i=r['block'];h=r['held'];s=wave[i]
            inp=v[i],y[i],h
            memo={}
            values={}
            for mode,g in graphs.items():
                m=g[i]
                key=m.tobytes()
                if key not in memo:
                    memo[key]=expected(*inp,m,s,beta)
                values[mode]=memo[key]
            replay=empirical(*inp,graphs['whole'][i],s,beta,draws=256,seed=[n,fil,i,h])
            a,b,c=values['whole']
            rec=dict(**r,beta=beta,edges=graphs['whole'][i].sum()//2,chance=1./r['choices'],direct=a,eeg=b,joint=c,
                prior_l1=abs(a-r['forecast']),prior_diff=a-r['forecast'],design_gain=a-1/r['choices'],gain=c-b)
            for mode,scores in values.items():
                assert abs(b-scores[1])<1.e-12
                if mode=='whole':continue
                rec[mode+'_direct']=scores[0]
                rec[mode+'_joint']=scores[2]
                rec[mode+'_delta']=scores[2]-b
                rec[mode+'_different']=np.count_nonzero(graphs[mode][i]!=graphs['whole'][i])//2
                rec[mode+'_edges']=graphs[mode][i].sum()//2
            for m,q in zip(MEASURES,replay):rec['sample_'+m]=q
            rows.append(rec)
    return rows


def summary(n,v):
    outputs=[];tests=[];fit=[];people=[]
    for (tag,stage,h),d in v.groupby(['study','part','held']):
        labels=dict(study=tag,part=stage,held=h)
        means=d.groupby(['person','visit']).mean(numeric_only=True).groupby('person').mean()
        people.append(means.assign(**labels).reset_index())
        meta=dict(**labels,people=len(means),files=d.file.nunique(),decisions=len(d),draws=256*len(d))
        r=dict(**meta,prior=means.forecast.mean(),observed=means.direct.mean(),max_error=d.prior_l1.max(),
               abs_error=d.prior_l1.mean(),mean_beta=means.beta.mean())
        for method in MEASURES:
            r[method+'_exact']=means[method].mean()
            r[method+'_simulation']=means['sample_'+method].mean()
            r[method+'_simulation_error']=r[method+'_simulation']-r[method+'_exact']
        r['edges']=d.edges.sum()
        for m in ['shared','independent','permuted']:
            if m+'_edges' in d:
                r[m+'_edges']=d[m+'_edges'].sum()
                r[m+'_changed']=d[m+'_different'].sum()
        fit.append(r)
        I=idx(tag,[0]*len(means),seed=n)
        metrics=['chance','direct','eeg','joint','design_gain','gain']
        metrics+=[m+'_'+s for m in ['shared','independent','permuted']for s in ('direct','joint','delta')if m+'_'+s in means]
        for k in metrics:
            x=means[k].to_numpy()
            rec=interval(x,I)
            outputs.append(dict(**meta,metric=k,minimum=x.min(),maximum=x.max(),**rec))
            if k in ['design_gain','gain']and stage=='held' and (h==1 or n==555):
                pp,mm,pval=sign_test(x)
                tests.append(dict(**meta,metric=k,positive=pp,negative=mm,p_raw=pval,**rec))
    r=pd.DataFrame(tests)
    assert len(r)==(4 if n==555 else 6)
    r['p_holm']=adjust(r.p_raw)
    # S532 found that the two BNCI studies reused complete scripts. Identical
    # deterministic opportunity scores from multiple people do not supply
    # independent schedules. Retain the planned calculation for transparency.
    r['interpretation']=np.where((n==556)&(r.metric=='design_gain'),
        'descriptive_only_shared_script','participants_conditional_on_recorded_schedules')
    tab(n,'effects',pd.DataFrame(outputs))
    tab(n,'tests',r)
    tab(n,'replay',pd.DataFrame(fit))
    v.to_csv(OUT[n]/'decisions.csv.gz',index=False)
    pd.concat(people,ignore_index=True).to_csv(OUT[n]/'subjects.csv',index=False)
    print(pd.DataFrame(fit)[['study','part','held','prior','observed','eeg_exact','joint_exact','max_error',
                        'direct_simulation_error']].round(7).to_string(index=False))
    print(r[['study','held','metric','positive','negative','estimate','ci025','ci975','p_holm']].round(7).to_string(index=False))


def run(n):
    assert pd.read_csv(ROOT/f'results/S{n}/seal.csv').iloc[0].to_dict()==fingerprint(n)
    d=pd.read_csv(OUT[n]/'expected.csv')
    jobs=[(n,k,s.to_dict('records'))for k,s in d.groupby('file')]
    rows=[]
    with ProcessPoolExecutor(3)as pool:
        for i,q in enumerate(pool.map(assess,jobs),1):
            rows.extend(q)
            if i%7==0:print('replayed',i,flush=True)
    summary(n,pd.DataFrame(rows))


if __name__=='__main__':run(int(sys.argv[1]))
