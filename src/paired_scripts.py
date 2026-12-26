"""S401. Compare which of two different instructions goes with which recording
conditional on EXACT equality of the entire ordered physical membership matrix.
Uses existing held top-choice probabilities, not stimulus classes for prediction.
"""
from itertools import combinations
import numpy as np
import pandas as pd
from first_order import BASE,tab
from external_readout import BNCI,TU,OUT as FOLDER
from appliance_eeg import interval,idx

OUT=BASE/'s401out'


def compare(p,y,a,b):
    # A post hoc matching task. Evaluate labels only after predictions are frozen.
    true=p[a,y[a]]+p[b,y[b]]
    swapped=p[a,y[b]]+p[b,y[a]]
    ties=np.isclose(true,swapped,rtol=0,atol=1e-12)
    return np.where(ties,.5,true>swapped),true-swapped


def run():
    OUT.mkdir(exist_ok=True)
    metrics=[];coverage=[];paired=[];private=[]
    for h,tag in enumerate(BNCI+TU):
        d=pd.read_csv(FOLDER/(tag+'.csv')).sort_values(['person','number'])
        arr={m:v.reset_index(drop=True)for m,v in d.groupby('model')}
        z=arr['eeg']
        k=int(z.k.iloc[0]);y=z.y.to_numpy()
        assert z.k.nunique()==1
        p,n=z.person.to_numpy(),z.number.to_numpy()
        assert not z.duplicated(['person','number']).any()
        for v in arr.values():
            assert np.array_equal(v[['person','number','y','sequence']],z[['person','number','y','sequence']])
        pred={m:v[['p%d'%j for j in range(k)]].to_numpy()for m,v in arr.items()}
        C=[(i,j)for _,v in z.groupby('sequence') for i,j in combinations(v.index,2) if y[i]!=y[j]]
        u,r=np.array(C,dtype=int).reshape(-1,2).T
        own=p[u]==p[r]
        kinds={'within':own,'between':~own,'between_same_ordinal':(~own)&(n[u]==n[r]),
               'between_other_ordinal':(~own)&(n[u]!=n[r])}
        disjoint=np.zeros(len(C),bool);seen=set()
        rng=np.random.default_rng(4010+h)
        for j in rng.permutation(np.flatnonzero(own)):
            if u[j]in seen or r[j]in seen:continue
            disjoint[j]=True;seen.update([u[j],r[j]])
        kinds['within_disjoint']=disjoint
        for name,keep in kinds.items():
            a,b=u[keep],r[keep]
            covered=np.unique(np.r_[a,b])
            people=np.unique(p[covered])
            within=name.startswith('within')
            meta=dict(tag=tag,subset=name,persons=len(people),pairs=len(a),commands=len(covered),total=len(z))
            coverage.append(dict(**meta,schedules=z.sequence.iloc[covered].nunique(),
                source_people=z.person.nunique(),total_schedules=z.sequence.nunique()))
            if not len(a):continue
            x={}
            for m in ['eeg','pre','order','first','joint','ordinal','prior','same_script','sym_joint']:
                hits,gap=compare(pred[m],y,a,b)
                if within and m in ('order','first','prior','same_script'):
                    assert (hits==.5).all(),(tag,m)
                if within:
                    v=pd.DataFrame(dict(person=p[a],hit=hits,gap=gap))
                    df=v.groupby('person').mean()
                    x[m]=df.hit
                    for who,j in df.iterrows():
                        private.append(dict(**meta,person=who,model=m,accuracy=j.hit,gap=j.gap))
                    j=idx(tag,[tag]*len(df),seed=401)
                    res=interval(df.hit.to_numpy(),j) if len(df)>1 else dict(estimate=df.hit.iloc[0],ci025=np.nan,ci975=np.nan)
                else:res=dict(estimate=hits.mean(),ci025=np.nan,ci975=np.nan)
                metrics.append(dict(**meta,model=m,pair_mean=hits.mean(),tie_fraction=(hits==.5).mean(),
                                    mean_margin=gap.mean(),**res))
            if within:
                for first,second in [('eeg','order'),('eeg','pre'),('joint','eeg'),('eeg','ordinal')]:
                    v=(x[first]-x[second]).to_numpy()
                    r0=interval(v,j) if len(v)>1 else dict(estimate=v[0],ci025=np.nan,ci975=np.nan)
                    paired.append(dict(**meta,contrast=first+'_minus_'+second,**r0))
    for key,v in [('coverage',coverage),('accuracy',metrics),('paired',paired)]:tab(401,key,v)
    pd.DataFrame(private).to_csv(OUT/'summary.csv',index=False)
    print(pd.DataFrame(metrics).query("subset.str.startswith('within')",engine='python').pivot(
                index=['tag','subset','persons','pairs'],columns='model',values='estimate').round(4).to_string())


if __name__=='__main__':run()
