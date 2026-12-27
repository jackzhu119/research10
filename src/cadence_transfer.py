"""S492. Freeze cadence from other recordings only; apply across BrainForm and Lee."""
import sys
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from blind_bags import panel,name,STORE
from brainform_raw import F,K
from whole_run_views import DEST
from whole_run_inference import OUT as PRED
from binned_phase import orthogonal,OUT as PREVIOUS
from bin_control import fixed_map,project
from periodic_order import apply_word
from periodic_scores import score,percycle
from interval_integral import projection,predict,theory
from appliance_eeg import idx,interval,collect
from first_order import BASE,ROOT,tab,LCD
from rotation_decomposition import save

OUT=BASE/'s492out'
METHODS=('integral','single','previous')


def cadence(arrays):
    return int(np.rint(np.median(np.concatenate([np.diff(np.sort(t))for t in arrays]))))


def blind(features,grid,delta,mode):
    origin,path,links=predict(features,grid,delta,mode)
    return origin,path,links


def decode(X,grid,step,word,perm):
    n=len(X)
    result={}
    for mode in METHODS:
        origin,path,links=blind(X[perm],grid,step,mode)
        order=np.full(n,-1,int)if path is None else perm[path]
        adj=np.r_[perm,n][links][np.argsort(perm)]
        vote=apply_word(path,word,n)[np.argsort(perm)]
        result[mode]=dict(first=perm[origin],order=order,next=adj,vote=vote)
    return result


def packet(job):
    a,step=job
    key=name(a)
    where=OUT/'blind'/(key+'.npz')
    if where.is_file():return
    x,q,_,_=fixed_map(250)
    with np.load(F/a.archive/('%03d.npz'%a.idx))as v:t=v['t'];X=v['X']
    with np.load(STORE/'blind'/(key+'.npz'))as z:w=z['word']
    rng=np.random.default_rng([491]+list(key.encode()))
    grid=x[4:]
    ii=t[:,None]+np.arange(x[0],x[-1])
    e=X[ii]
    states=dict(raw=project(e,q,True)[0],
        gaussian=project(rng.normal(size=X.shape)[ii],q,True)[0],
        independent=project(rng.normal(size=e.shape),q,True)[0])
    op,exact=projection(grid,step)
    if not exact.all():raise ValueError('the 250 Hz primary needs coincident endpoints')
    # Test the integral identity on original native values before normalization.
    v=e[:,50:]
    f=np.stack([v[:,l:r].mean(1)for l,r in zip(grid,grid[1:])],axis=1)
    full=np.stack([v[:,j*step:(j+1)*step].mean(1)for j in range(len(op))],axis=1)
    error=np.max(np.abs(op@f-full))/(np.max(np.abs(v))or 1)
    if error>2.e-14:raise ValueError('mass mismatch')
    if a.tag=='primary':
        with np.load(DEST/K/(a.source+'.npz'))as z:fe=z['post'].astype(float)
        with np.load(PRED/K/(a.source+'.npz'))as z:b=z['erp_w']
        states.update(release=fe,rotated=fe@orthogonal(b))
    results=dict(grid=grid,delta=step,conservation=error)
    with np.load(PREVIOUS/'blind'/(key+'.npz'))as prior:
        for mode,features in states.items():
            Z=features.astype(float).reshape(len(t),12,8)
            perm=rng.permutation(len(t))
            calls=decode(Z,grid,step,w,perm)
            for k,h in [('first','first'),('next','adjacent'),('vote','vote'),('order','route')]:
                np.testing.assert_array_equal(calls['previous'][k],prior[mode+'_'+h])
            for kind,d in calls.items():
                for k,m in d.items():results[mode+'_'+kind+'_'+k]=m
    save(where,**results)


def produce():
    p,h=panel()
    times={}
    for a in p.itertuples():
        with np.load(F/a.archive/('%03d.npz'%a.idx))as v:times[name(a)]=v['t']
    all_step=cadence(list(times.values()))
    settings={who:cadence([times[name(a)]for a in p.itertuples()if a.unit!=who])for who in np.unique(p.unit)}
    jobs=[(SimpleNamespace(**a._asdict()),settings[a.unit]if a.tag=='primary'else all_step)
                       for a in pd.concat([p,h]).itertuples()]
    with ProcessPoolExecutor(3)as pool:list(pool.map(packet,jobs))
    print('BrainForm fixed-cadence calls',len(jobs),set(settings.values()),flush=True)


def forecast_lee(g):
    # Same anonymized bags, 16 bins and original shuffle as S379.
    raw=collect(g,['key','person','order','lag','digits','cue'],'s379features')
    b=collect(g,['key','phase','frame','flash','digits'])
    test=b.phase=='Q'
    b.key,b.flash,b.digits=b.key[test],b.flash[test],b.digits[test]
    lookup={f'{v}-{j}':i for i,(v,j)in enumerate(zip(b.key,b.frame[test]))}
    assert set(lookup)==set(raw.key)
    steps={p:cadence(raw.lag[raw.person!=p])for p in set(raw.person)}
    allrows=[];details={}
    grid=np.arange(17)*25
    for i,k in enumerate(raw.key):
        j=lookup[k];p=raw.person[i];D=steps[p]
        order=raw.order[i]
        z=b.flash[j][order,6:22].astype(float)
        assert np.array_equal(b.digits[j][order]+1,raw.digits[i])
        label=raw.cue[i]
        true=np.argsort(order);n=len(z)
        for m in METHODS:
            first,path,adj=blind(z,grid,D,m)
            seq=np.full(n,-1,int)if path is None else path
            details[str(i)+'_'+m]=np.r_[first,seq,adj]
            links=np.r_[order,n][adj][true]
            allrows.append(dict(site=g,id=k,unit=p,method=m,spacing=D,
                first=int(first==true[0]),complete=int(path is not None),
                full=int(np.array_equal(seq,true)),prediction=int(raw.digits[i][first]==label),
                forward=np.sum(links[:-1]==np.arange(1,n))/(n-1)))
    d=pd.DataFrame(allrows)
    ref=pd.read_csv(ROOT/'results/S379/reconstruction.csv')
    t=ref[(ref.g==g)&(ref.method=='binned')].iloc[0]
    u=d[d.method=='previous']
    if (u['first'].sum(),u.full.sum(),u.prediction.sum())!=(t.origins,t.complete,t.command_hits):
        raise ValueError('S379 parity')
    save(OUT/(g+'-calls.npz'),**details)
    d.to_csv(OUT/(g+'-out.csv.gz'),index=False)
    print(g,len(u),set(steps.values()))


def evaluate():
    p,h=panel()
    rows=[];analytic=[];check=[]
    for a in pd.concat([p,h]).itertuples():
        key=name(a)
        with np.load(F/a.archive/('%03d.npz'%a.idx))as z:y=z['trigger'][:,2]==1;t=z['t']
        with np.load(OUT/'blind'/(key+'.npz'))as z:
            d=int(z['delta'])
            grid=tuple(z['grid'].tolist())
            check.append(dict(id=key,error=z['conservation'].item(),nominal=d))
            signals=[k[:-15]for k in z.files if k.endswith('_integral_first')]
            assert len(signals)==(5 if a.tag=='primary'else 3)
            for m in METHODS:
                if a.tag=='primary':
                    y1=[theory(grid,d,int(step),m)for step in np.diff(t)[:-1]]
                    y2=[theory(grid,d,int(step),m)for step in t[2:]-t[:-2]]
                    gap=np.array(y2)-np.array(y1)
                    d0=theory(grid,d,d,m)
                    d1=theory(grid,d,d*2,m)
                    rec=dict(method=m,nominal_next=d0,nominal_second=d1,comparisons=len(gap),
                        prefer_second=int((gap>1.e-12).sum()),prefer_first=int((gap< -1.e-12).sum()))
                for signal in signals:
                    prefix=signal+'_'+m+'_'
                    path=z[prefix+'order'];first=z[prefix+'first'].item();links=z[prefix+'next']
                    vote=z[prefix+'vote'];steps=links-np.arange(len(t))
                    if a.tag=='primary'and signal in ('release','gaussian'):
                        rec[signal+'_actual_next']=int((steps[:-1]==1).sum())
                        rec[signal+'_actual_second']=int((steps[:-2]==2).sum())
                        rec[signal+'_agree_second']=int(((steps[:-2]==2)&(gap>1.e-12)).sum())
                    credit=percycle(vote,y)
                    rows.append(dict(source=a.tag,id=key,unit=a.unit,signal=signal,model=m,
                       first=int(first==0),complete=int(path[0]>=0),full=int(np.array_equal(path,np.arange(len(t)))),
                       perfect=int(np.array_equal(vote,y)),forward=np.mean(steps[:-1]==1),
                       credit=np.nansum(credit),eligible=np.isfinite(credit).sum(),**score(vote,y)))
                if a.tag=='primary':analytic.append(rec)
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'phase.csv.gz',index=False)
    out=[]
    for (group,signal,m),v in frame.groupby(['source','signal','model']):
        meta=dict(source=group,signal=signal,model=m,units=v.unit.nunique(),streams=len(v),first=v['first'].sum(),
               complete=v.complete.sum(),full=v.full.sum(),perfect=v.perfect.sum(),
               eligible=v.eligible.sum(),hits=v.credit.sum())
        for key in ['auc','cycle','forward']:
            u=v.groupby('unit')[key].mean().dropna().to_numpy()
            I=idx(group,[0]*len(u),seed=492)
            out.append(dict(**meta,metric=key,scored=len(u),**interval(u,I)))
    table=pd.DataFrame(out)
    tab(492,'brainform',table)
    counts=pd.DataFrame(analytic).groupby(['method','nominal_next','nominal_second']).sum().reset_index()
    counts['max_conservation_error']=max(x['error']for x in check)
    tab(492,'geometry',counts)
    print(counts.to_string(index=False))
    print(table.query("metric=='cycle' and (source=='primary' or (signal=='raw' and model=='integral'))")[
        ['source','signal','model','first','complete','full','hits','eligible','estimate']].to_string(index=False))


def report_lee():
    r=pd.concat([pd.read_csv(OUT/(k+'-out.csv.gz'))for k in (*LCD,'BS')],ignore_index=True)
    r['who']=r.site+'-'+r.unit.astype(str)
    reports=[]
    for g in (*LCD,'LCD','BS'):
        d=r[r.site.isin(LCD)if g=='LCD'else r.site==g]
        for k,v in d.groupby('method'):
            b=v.groupby('who')[['first','full','prediction','forward']].mean()
            I=idx(g,[0]*len(b),seed=492)
            for key,w in b.items():
                reports.append(dict(device=g,model=k,metric=key,people=len(b),commands=len(v),
                         minimum_spacing=v.spacing.min(),maximum_spacing=v.spacing.max(),complete=v.complete.sum(),
                         full=v.full.sum(),first=v['first'].sum(),correct=v.prediction.sum(),
                         **interval(w.to_numpy(),I)))
    tab(492,'appliances',reports)
    print(pd.DataFrame(reports).query("device in ['LCD','BS'] and metric=='prediction'")[
          ['device','model','commands','complete','full','correct','estimate']].to_string(index=False))


if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='prepare':produce()
        elif k=='assess':evaluate()
        elif k=='lee':report_lee()
        else:forecast_lee(k)
