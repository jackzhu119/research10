"""S598. Predeclared contrasts of both frozen classifier and unscaled Pz."""
from itertools import combinations
import numpy as np
import pandas as pd
from guard_score import read,fits,truths,data,TAGS,BASE,ROOT,tab,assess,holm
from reciprocal_board import evaluate,support
from openbmi_speller import FEATURE,CH
from matrix_views import OB,name
from language_inputs import DATA
from bin_control import fixed_map
from typing_packets import digest

OUT=BASE/'s598out'


def sensor(q,keys):
    if q.panel=='Lee':
        with np.load(FEATURE/name(OB,q.person,q.visit,'test'))as z:
            x=z['x'].reshape(36,60,32,10)
        return x[:,:,CH.index('Pz'),4:6].mean(-1)
    key=keys[q.panel,q.person,q.visit,0]
    with np.load(DATA/'wave'/(key+'.npz'))as z:x=z['raw'].astype(float)
    a,b=np.rint(np.array([.32,.48])*256).astype(int)-fixed_map(256)[0][0]
    assert (a,b)==(133,174)
    return x[:,a:b].mean(1).reshape(10,-1)


def contrasts():
    assert digest(list(FEATURE.glob('*.npz')))==pd.read_csv(ROOT/'results/S585/feature_seal.csv').iloc[0].to_dict()
    pool={(tag,int(a.person),int(a.prompt),0):a for tag in TAGS for a in data(tag)}
    keys={k:u.key for k,u in pool.items()};d={k:u.label for k,u in pool.items()}
    rec=[];info=[]
    for q in fits().itertuples():
        if q.panel not in ['Lee',*TAGS]or q.branch!='native'or q.head=='oas4':continue
        y=truths(q,d)
        x=read(q);pz=sensor(q,keys)
        meta=dict(panel=q.panel,file=q.key,person=q.person)
        a=x['layout']
        roles=a[np.arange(len(a)),:,y].astype(bool)
        info.append(dict(**meta,n=len(y),distinct=len(np.unique(y)),
            eligible=sum(y[i]!=y[h]for i,h in combinations(range(len(y)),2)),
            target_Pz=pz[roles].mean(),else_Pz=pz[~roles].mean()))
        for i,h,k,measure,error,r in evaluate(a,x['tick'],y,x['scores'][0],pz):
            rec.append(dict(**meta,left=i,right=h,first=y[i],second=y[h],
                           design=k,measure=measure,max_error=error,**r))
    print(support.cache_info())
    return pd.DataFrame(rec),pd.DataFrame(info)


def report(v,files):
    results=[]
    schemes=[('candidate','logit'),('candidate_fixed','logit'),('flash','logit'),
             ('flash_separated','logit'),('flash','Pz'),('flash_separated','Pz')]
    for panel,g in files.groupby('panel'):
        for design,m in schemes:
            q=v[(v.panel==panel)&(v.design==design)&(v.measure==m)]
            kinds='description'
            if design in ['candidate','flash']:kinds='primary'if m=='logit'else 'sensor'
            header=dict(panel=panel,design=design,measure=m,family=kinds,all_people=g.person.nunique(),
                all_files=len(g),commands=g.n.sum(),available_pairs=g.eligible.sum(),files=q.file.nunique(),
                targets=len(set(q['first'])|set(q['second'])),pairs=len(q),n_comparisons=q.n.sum(),ties=q.ties.sum(),
                max_cancel_error=q.max_error.max())
            if not len(q):
                results.append(dict(**header,n=0,p_sign=1.));continue
            person=q.groupby('person')[['probability','mean']].mean()
            u=assess(person.probability-.5,598)
            w=assess(person['mean'],598)
            results.append(dict(**header,**u,probability=.5+u['mean'],prob_lo=.5+u['lo'],prob_hi=.5+u['hi'],
                         mean_contrast=w['mean'],raw_lo=w['lo'],raw_hi=w['hi']))
    s=pd.DataFrame(results)
    for label,n in [('primary',8),('sensor',4)]:
        ok=s.family==label
        assert sum(ok)==n
        s.loc[ok,'p_holm']=holm(s.loc[ok,'p_sign'])
    tab(598,'reversals',s)
    a=files.groupby(['panel','person'])[['target_Pz','else_Pz']].mean()
    rows=[]
    for p,z in a.groupby('panel'):
        rows.append(dict(panel=p,**assess(z.target_Pz-z.else_Pz,598)))
    tab(598,'sensor',rows)
    print(s[['panel','design','measure','n','pairs','n_comparisons','probability',
          'better','worse','p_holm']].round(5).to_string(index=False))


def run():
    v,d=contrasts()
    OUT.mkdir(exist_ok=True)
    v.to_csv(OUT/'reversals.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    d.to_csv(OUT/'files.csv',index=False)
    report(v,d)


if __name__=='__main__':run()
