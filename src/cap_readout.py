"""S576. True decisions and retained performance, keeping failures within person."""
from hashlib import sha256
import sys
import numpy as np
import pandas as pd
from robust_cap import DESIGNS,model,DEPLOY
from rest_compare import (roster,read,assess,holm,average,auc,ROOT,DEST,tab,digest)


def study(name,keys):
    models=model()
    rows=[]
    for i,k in enumerate(keys):
        y,v=read(k)
        query=~v['prefix']
        y=y[query]
        base=v['full'][:,query]-v['full_rest'if'full_rest'in v else'full_pre'][:,None]
        with np.load(DEPLOY/(k+'.npz'))as z:
            for design in ['full']+DESIGNS:
                sites=['all']+(list(models[design]) if design!='full'else [])
                s=z[design] if design!='full' else base[None,:,:]
                m=average(y,s,base)
                m['auc']=auc(y,s).mean(-1)
                for j,t in enumerate(sites):
                    vals={u:x[j]for u,x in m.items()}
                    rows.append(dict(dataset=name,i=i,design=design,lost=t,**vals))
    d=pd.DataFrame(rows)
    d.to_csv(DEST/('cap-'+name+'.csv'),index=False)
    return d


def score(tag):
    sites=[];levels=[];effects=[];envelopes=[]
    seals=pd.read_csv(ROOT/f'results/S576/seal_{tag}.csv').set_index('dataset')
    for name,keys in roster(tag):
        stamp=sha256(''.join(digest(DEPLOY/(k+'.npz'))for k in keys).encode()).hexdigest()
        assert stamp==seals.loc[name,'digest']
        d=study(name,keys)
        metrics=['ba','lower','left','right','accuracy','agree','corrected','broken','auc']
        a={}
        for design,g in d.groupby('design'):
            fixed=g[g.lost=='all'].set_index('i')[metrics]
            a[design,'intact']=fixed
            if design=='full':continue
            t=g[g.lost!='all']
            for lost,v in t.groupby('lost'):
                sites.append(dict(dataset=name,design=design,lost=lost,n=len(v),
                                  **v[metrics].mean().to_dict()))
            avg=t.groupby('i')[metrics].mean()
            worst=t.groupby('i')[['ba','lower','accuracy','auc']].min()
            a[design,'mean']=avg
            a[design,'worst_person']=worst
            risk=t.groupby('lost').ba.mean()
            envelopes.append(dict(dataset=name,design=design,n=len(fixed),worst_population_site=risk.idxmin(),
                worst_population_ba=risk.min(),mean_person_worst_ba=worst.ba.mean(),mean_failure_ba=avg.ba.mean(),
                mean_person_loss=(fixed.ba-avg.ba).mean(),worst_person_loss=(fixed.ba-worst.ba).mean()))
        for (design,case),g in a.items():
            levels.append(dict(dataset=name,design=design,case=case,n=len(g),**g.mean().to_dict()))
        for case in ['intact','mean','worst_person']:
            for method in DESIGNS:
                for compare in (['legacy','intact_opt','full','self']if method=='robust'else['full','self']):
                    if compare=='self' and case=='intact':continue
                    other=a[method if compare=='self' else compare,'intact' if compare in ('self','full')else case]
                    for met in ('ba','lower','accuracy','auc'):
                        v=a[method,case][met]-other[met]
                        effects.append(dict(dataset=name,design=method,case=case,vs=compare,metric=met,
                                      **assess(v.to_numpy(),576)))
        print(name,len(keys),'verified',flush=True)
    for k,t in [('site',sites),('performance',levels),('changes',effects),('risk',envelopes)]:
        tab(576,k+'_'+tag,t)
    if tag=='1':
        main=pd.DataFrame([r for r in effects if r['dataset']=='Lee1_test' and r['design']=='robust'
            and r['metric']=='ba' and (r['case'],r['vs'])in [('mean','legacy'),('mean','intact_opt'),('worst_person','legacy')]])
        assert len(main)==3
        main['holm']=holm(main.p_sign);tab(576,'primary',main)
        print(main.to_string(index=False))


if __name__=='__main__':score(sys.argv[1])
