"""Score sealed event-weight allocations. No access to withheld data for model fitting."""
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from appliance_eeg import idx,interval
from verify_filtered_nominal import verify
from verify_list_controls import check
from retained_alternatives import voter,support
from zheng_forecast import check as panel,load
from zheng_design import OUT as PHYS
from reciprocal_mass import evaluate
from balance_events import OUT,PRUNING,digest


def validate():
    verify();check()
    for n,f in OUT.items():
        assert digest(list((f/'weights').glob('*.npz')))==pd.read_csv(ROOT/f'results/S{n}/seal.csv').iloc[0].to_dict()
    prev=[(540,'seal',[PHYS/'scores']),(545,'inputs',[PRUNING/'keys']),(545,'seal',[PRUNING/'calls',PRUNING/'won'])]
    for n,kind,folders in prev:
        assert digest([p for f in folders for p in f.glob('*.npz')])==pd.read_csv(ROOT/f'results/S{n}/{kind}.csv').iloc[0].to_dict()


def credits(t,m,z):
    score=np.broadcast_to(z,m.shape)
    a=evaluate(t,score,m)
    if not m.sum():return a
    # Second calculation on explicitly flattened positive/competitor pairs.
    i,j=np.nonzero(m)
    q=np.sign((score[i,t[i]]>score[i,j]).astype(int)-(score[i,t[i]]<score[i,j]).astype(int))
    np.testing.assert_allclose(a,np.average(.5+.5*q,weights=m[i,j]),atol=1.e-12)
    return a


def record(t,m,z,static):
    ans=[]
    r=m.sum(1)
    pairs=np.count_nonzero(m)
    for name,score in z.items():
        a=credits(t,m,score)
        if name in static and r.sum():assert abs(a-.5)<1.e-12
        ans.append(dict(method=name,auc=a,mass=r.sum(),active=(r>0).sum(),pairs=pairs,sumsq=r@r,
                       guaranteed=name in static))
    return ans


def won():
    dist=np.stack([np.bincount([q for _,q,_ in support(k)],minlength=21)for k in range(1,56)])
    data=[]
    for k in range(1,56):
        group='pilot'if k==4 else'held'
        items=support(k)
        with np.load(OUT[547]/'weights'/f'{k:03d}.npz')as a:
            t=a['target'];g=a['stream']
            v=voter(k);scores=np.zeros_like(a['half'])
            for i,(j,q,allowed)in enumerate(items):
                assert g[i]==j and t[i]==q
                assert (np.flatnonzero(a['possible'][i])==allowed[allowed!=q]).all()
                scores[i,allowed]=v[j]
            flips=np.stack([np.bincount(t[g//20!=h],minlength=21)for h in range(2)])
            z=dict(early=-np.arange(21),donors=dist.sum(0)-dist[k-1],opposite_half=flips[g//20],eeg=scores)
            for tag in ['raw','person','half']:
                if tag=='raw':m=a['possible']/a['possible'].sum(1)[:,None]
                else:m=a[tag]
                static={'early','donors','opposite_half'}if tag=='half'else {'early','donors'}if tag=='person'else set()
                if tag=='half':
                    for h in range(2):
                        ix=g//20==h
                        for key in static:
                            assert abs(credits(t[ix],m[ix],np.broadcast_to(z[key],m.shape)[ix])-.5)<1.e-12
                data.extend(dict(part=group,person=k,scheme=tag,**v)for v in record(t,m,z,static))
    d=pd.DataFrame(data)
    d.to_csv(OUT[547]/'people.csv',index=False)
    ans=[]
    for (part,scheme,name),h in d.groupby(['part','scheme','method']):
        v=h.auc.to_numpy();assert np.isfinite(v).all()
        b=interval(v,idx(part,[0]*len(h),seed=547))
        ans.append(dict(part=part,scheme=scheme,method=name,people=len(v),denominator=len(v)*40,mass=h.mass.sum(),
            coverage=h.mass.sum()/(40*len(v)),pairs=h.pairs.sum(),active=h.active.sum(),
            kish_rows=h.mass.sum()**2/h.sumsq.sum(),pooled=np.average(v,weights=h.mass),**b))
    tab(547,'scores',ans)
    print(pd.DataFrame(ans).iloc[:12][['scheme','method','mass','kish_rows','estimate','ci025','ci975']].round(6).to_string(index=False))


def devices():
    z=[]
    for task in ['DL','EL','TV','BS']:
        for path in sorted((OUT[548]/'weights').glob(task+'*.npz')):
            with np.load(path)as a:
                t=a['target'];w=a['weights']
                raw=(np.arange(w.shape[1])!=t[:,None])/(w.shape[1]-1)
                s=-np.arange(w.shape[1])
                score=credits(t,w,s)
                if w.sum():assert abs(score-.5)<1.e-12
                z.append(dict(task=task,person=int(path.stem[2:]),mass=w.sum(),choices=len(w),early=credits(t,raw,s),
                              first=np.sum(t==0),balanced=score))
    d=pd.DataFrame(z)
    d.to_csv(OUT[548]/'devices.csv',index=False)
    tab(548,'appliances',d.groupby('task').agg(people=('person','size'),choices=('choices','sum'),first=('first','sum'),
        raw_early=('early','mean'),mass=('mass','sum'),estimable_people=('balanced','count'),balanced_early=('balanced','mean')).reset_index())


def zheng(p,files):
    x=load(files)['y'].reshape(2,42,100)
    with np.load(PHYS/'scores'/f'{p:03d}.npz')as a:
        v=a['eeg'].reshape(2,42,100)
        pos=a['explicit'].reshape(2,42,100,4)
    ans=[]
    with np.load(OUT[548]/'weights'/f'zheng{p:03d}.npz')as a:
        for h in range(2):
            g=a[f'stream{h}'];t=a[f'target{h}']
            u,b=np.nonzero(x[h])
            np.testing.assert_array_equal(g,u);np.testing.assert_array_equal(t,b)
            scores=dict(early=-np.arange(100),late=np.arange(100),opposite_day=x[1-h].sum(0),
                 interior=pos[h,g,:,0],spaced=pos[h,g,:,1])
            static=set(scores)
            scores['eeg']=v[h,g]
            full=[];pruned=[];keep=[]
            for j in files[3*h:3*h+3]:
                f=f'{j:03d}.npz'
                with np.load(PRUNING/'keys'/f)as m,np.load(PRUNING/'calls'/f)as y:
                    key=m['pruned']
                    full.append(y['full_recorded_score'])
                    s=np.zeros(1400);s[key]=y['pruned_recorded_score']
                    pruned.append(s)
                    keep.append(np.isin(np.arange(1400),key))
            cut=np.stack(keep).reshape(42,100)
            scores['full_context']=np.stack(full).reshape(42,100)[g]
            for name in ['whole','pruned']:
                eligible=~x[h,g]
                if name=='pruned':
                    eligible&=cut[g]
                    scores['pruned_context']=np.stack(pruned).reshape(42,100)[g]
                chosen=a[name+str(h)]
                assert not np.any(chosen[~eligible]) and np.allclose(chosen.sum(1),1)
                for policy,m in [('balanced',chosen),('raw',eligible/eligible.sum(1)[:,None])]:
                    rec=record(t,m,scores,static if policy=='balanced'else set())
                    ans.extend(dict(person=p,dyad=(p+1)//2,day=h,context=name,scheme=policy,**q)for q in rec)
    return ans


def external():
    devices()
    d=pd.DataFrame([q for p,h in panel().groupby('person')for q in zheng(p,h.file.to_numpy())])
    d.to_csv(OUT[548]/'days.csv',index=False)
    ans=[]
    for (arm,scheme,name),h in d.groupby(['context','scheme','method']):
        assert len(h)==28
        b=h.groupby('dyad').auc.mean().to_numpy()
        ans.append(dict(context=arm,scheme=scheme,method=name,dyads=len(b),mass=h.mass.sum(),pairs=h.pairs.sum(),
            min_dyad=b.min(),max_dyad=b.max(),**interval(b,idx('dyad',[0]*len(b),seed=548))))
    tab(548,'external',ans)
    u=d[(d.context=='pruned')&(d.scheme=='balanced')].groupby(['dyad','method']).auc.mean().unstack()
    delta=(u.pruned_context-u.full_context).to_numpy()
    tab(548,'paired',[dict(contrast='pruned_minus_full_same_balanced_choices',dyads=len(u),gain=(delta>0).sum(),
                        minimum=delta.min(),maximum=delta.max(),**interval(delta,idx('dyad',[0]*len(u),seed=548)))])
    print(pd.DataFrame(ans).iloc[:16][['context','scheme','method','estimate']].round(6).to_string(index=False))


if __name__=='__main__':
    validate();won();external()
