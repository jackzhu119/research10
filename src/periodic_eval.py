"""Separate the four positions, display changes, delays and nonstationarity."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from periodic_distance import distances,crops,diagnose,evaluate,synthetic
from prospective_pairs import groups,read
from mi_four import tangent
from multisite_source import sha
from stats_common import describe,holm

def direct(x,s,y,dt):
    d=distances(x);i=np.arange(len(d));m=i%4
    g=np.diff(s)!=0
    v,w,z,t=[d[m==j].mean() for j in range(4)]
    detail=dict(first=v,internal=w,second=z,external=t,pulse=t-w,
              within_internal=(v+z)*.5-w,first_internal=v-w,second_internal=z-w,
              across_internal=(v+z-w-t)/2)
    labels={'internal':m==1,'first':m==0,'second':m==2,'external':m==3,
              'switch':g&(m==3),'stable':~g&(m==3)}
    out=[]
    for label,mask in labels.items():
        if not mask.any():continue
        out.append(dict(position=label,n=mask.sum(),distance=d[mask].mean(),delay=dt[mask].mean(),
               opposite=(np.diff(y)[mask]!=0).mean(),change=g[mask].mean()))
    return detail,out

def observe(base):
    runs=[];positions=[]
    for key,num in [('NET',159),('Brandl',160)]:
        cohort=groups(base,key)['main']
        model=base/(key+str(num))
        refs=pd.read_csv(model/'receipts.csv').set_index('person')
        previous=pd.read_csv(model/'phase.csv')
        for p in cohort:
            f=model/refs.loc[p].file;assert sha(f)==refs.loc[p].sha256
            old=previous[previous.person==p]
            with np.load(f) as a:
                for d,h,v in read(base/(key+'Inputs'),p):
                    if (d==1 if key=='NET' else h==0):continue
                    prefix=f'd{d}r{h}_';n=len(v['cue'])
                    assert np.array_equal(v['y'],a[prefix+'y'])
                    row=dict(study=key,person=p,day=d,run=h,n=n,complete=n==(72 if key=='Brandl' else 32))
                    dt=np.diff(v['cue'])/v['fs']
                    for name in ['task','pre','early']:
                        b=old[(old.day==d)&(old.run==h)&(old.signal==name)&(old.method=='untrained')]
                        assert len(b)==2
                        for feature,x in [('no_train',tangent(v[name],np.eye(13))),
                                ('logit',np.diff(a[prefix+name+'_r'],axis=1))]:
                            result=diagnose(crops(x))
                            perf={k:evaluate(result[k]).mean() for k in ['equal','lower','high']}
                            margins={k+'_mean':(result[k]*[1,-1,1,-1]).mean() for k in ['equal','lower','high']}
                            z=dict(**row,signal=name,feature=feature)
                            term,table=direct(x,v['stim'],v['y'],dt)
                            runs.append(dict(**z,**perf,**margins,**term,
                                      previous=b.accuracy.mean() if feature=='no_train' else np.nan))
                            positions.extend({**z,'trials':n,**edge} for edge in table)
    return pd.DataFrame(runs),pd.DataFrame(positions)

def run(base,folder,dest):
    folder.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
    a,b=observe(base)
    a.to_csv(folder/'runs.csv',index=False);b.to_csv(folder/'positions.csv',index=False)
    pd.DataFrame(synthetic()).to_csv(dest/'synthetic.csv',index=False)
    fields=['equal','lower','high','previous','equal_mean','lower_mean','high_mean','pulse','within_internal',
            'first','internal','second','external','across_internal','first_internal','second_internal']
    table=[];pos=[];tests=[]
    for (study,sig,feature),g in a.groupby(['study','signal','feature']):
        key=dict(study=study,signal=sig,feature=feature)
        for scope,t in [('all',g),('full',g[g.complete])]:
            m=t.groupby('person')[fields].mean()
            table.append(dict(**key,scope=scope,people=len(m),runs=len(t),**m.mean()))
            if sig=='task' and feature=='no_train':
                for term,y in [('pulse',m.pulse),('within_internal',m.within_internal),
                   ('lower_null',m.lower-50),('lower_equal',m.lower-m.equal),('lower_old',m.lower-m.previous),
                   ('lower_mean',m.lower_mean),('position1',m.first_internal),('position2',m.second_internal)]:
                    primary=study=='Brandl' and ((term in ['pulse','within_internal'] and scope=='full') or
                              (term in ['lower_null','lower_equal'] and scope=='all'))
                    tests.append(dict(study=study,scope=scope,term=term,primary=primary,**describe(y)))
    for (study,sig,feature,position),t in b[b.complete].groupby(['study','signal','feature','position']):
        f=['distance','delay','opposite','change']
        v=t[f].mul(t.n,axis=0).groupby(t.person).sum().div(t.groupby('person').n.sum(),axis=0)
        pos.append(dict(study=study,signal=sig,feature=feature,position=position,people=len(v),edges=t.n.sum(),**v.mean()))
    q=pd.DataFrame(tests)
    q.loc[q.primary,'holm']=holm(q.p.fillna(q.sign_p)[q.primary])
    q.loc[q.primary,'sign_holm']=holm(q.sign_p[q.primary])
    q.to_csv(dest/'effects.csv',index=False)
    w=pd.DataFrame(table);w.to_csv(dest/'means.csv',index=False)
    pd.DataFrame(pos).to_csv(dest/'positions.csv',index=False)
    print(q[q.primary][['term','estimate','lo','hi','positive','holm','sign_holm']].round(5).to_string(index=False))
    print(w[(w.signal=='task')][['study','feature','scope','equal','lower','previous','pulse','within_internal']].round(4).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
