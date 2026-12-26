"""S411. Paired conditional uncertainty for the additive nuisance intervention."""
import sys
import numpy as np
import pandas as pd
from first_order import BASE,LCD,tab
from held_appliance import pool
from nuisance_pairs import OUT
from transfer_panel import OUT as REF
from appliance_eeg import hit,idx,interval,bits


def scores(name,mode):
    frames,people,y,fold=pool(name)
    k=frames[0].k
    device=np.array([f.g for f in frames])
    with np.load(REF/('group-'+name+'-real-real.npz'))as a:ref=dict(a)
    for i in range(5):
        with np.load(OUT/(name+'-'+mode+'-'+str(i)+'.npz'))as a:stored=dict(a)
        q=stored.pop('test')
        assert (fold[q]==i).all()
        for col in sorted(stored):
            if not col.startswith('rms_'):continue
            suffix=col[3:]
            scale=float(suffix[1:])
            n,repeats=stored[col].shape
            assert len(q)==n and (mode=='transport' or repeats==(24 if mode=='full'else k))
            metrics={'rms':stored[col]}
            for method,tag in [('svm','svm'),('lag','empirical'),('joint','joint_empirical'),('fixed_svm','joint_empirical')]:
                a=stored[method+suffix]
                if mode=='transport':
                    a=np.concatenate([a,ref[tag][q,None]],axis=1)
                r=a.shape[1]
                h=hit(a.reshape(-1,k),np.repeat(y[q],r))
                metrics['hit_'+method]=h.reshape(n,r)
                if method!='svm':
                    b=bits(a.reshape(-1,k),np.repeat(y[q],r))
                    metrics['loss_'+method]=b.reshape(n,r)
            metrics['hit_net']=metrics['hit_joint']-metrics['hit_svm']
            for key,z in metrics.items():
                if key=='rms' and mode=='transport':continue
                origin=z[:,0]
                other=z[:,1:].mean(1)
                mean=z.mean(1) if mode!='transport' else other
                yield pd.DataFrame(dict(family=device[q],person=people[q],number=q,mode=mode,scale=scale,
                    stat=key,aligned=origin,reference=mean,nonidentity=other,effect=origin-mean,
                    effect_excl=origin-other))


def summary(names,transport=False):
    data=[];deltas=[]
    for name in names:
        for i in range(5):
            with np.load(OUT/(name+'-check-'+str(i)+'.npz'))as a:
                deltas.append(dict(group=name,fold=i,**{key:float(a[key])for key in a}))
        for mode in ['clock','independent','colored']+(['full']if name=='LCD'else [])+(['transport']if transport else []):
            data+=list(scores(name,mode))
    h=pd.concat(data,ignore_index=True)
    h.to_csv(OUT/'effects.csv',index=False)
    aggregates=[]
    for g in (list(LCD)+['LCD']if 'LCD'in names else [])+(['BS']if 'BS'in names else []):
        subset=h[h.family.isin(LCD)if g=='LCD'else h.family==g]
        for (mode,scale,stat),v in subset.groupby(['mode','scale','stat']):
            assert not v.duplicated(['family','number']).any()
            vals=['aligned','reference','nonidentity','effect','effect_excl']
            w=v.groupby(['family','person'])[vals].mean()
            I=idx(g,w.index.get_level_values('family'),seed=411)
            entry=dict(g=g,mode=mode,scale=scale,stat=stat,people=len(w),blocks=len(v))
            for c in vals:
                u=w[c].to_numpy()
                row=interval(u,I)
                entry[c]=row['estimate']
                entry[c+'_low']=row['ci025'];entry[c+'_high']=row['ci975']
            aggregates.append(entry)
    tab(411,'check',deltas)
    tab(411,'nuisance',[x for x in aggregates if x['mode']!='transport'])
    if transport:
        fields=['g','stat','people','blocks','aligned','reference','effect','effect_low','effect_high']
        H=pd.DataFrame(aggregates).query("mode=='transport'")[fields]
        H=H.rename(columns={'aligned':'after','reference':'before'})
        tab(411,'transport',H)
    a=pd.DataFrame(aggregates)
    print(a.query("g in ['LCD','BS'] and scale in [0,1] and stat in ['hit_joint','hit_svm','hit_net']").round(4)[
      ['g','mode','stat','blocks','aligned','reference','effect','effect_low','effect_high']].to_string(index=False))


if __name__=='__main__':
    summary([u for u in sys.argv[1:]if u!='transport'],'transport'in sys.argv[1:])
