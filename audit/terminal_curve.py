"""S763: matched command risk sets and decision curves on natural stops."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np,pandas as pd
from terminal_inflation import (ROOT,BASE,clk,OUT,tab,FOCUS,seal,answers,split_max,paired,correct,digest)
from stop_curve import curve,matched

CAP={'J':73,'H':169,'M':120,'K':145}
SAVE=BASE/'s763audit'


def extract(a):
    y,b,o=answers(a)
    with np.load(clk.name(a,OUT))as f:
        ids=f['index'];score=f['stream'];p=f['position']
        cert=f['evidence'];prob=f['probability'];which=f['mask']
        factor=float(f['coefficient'])
    i=0;pos=0;paths=[]
    for j,(d,t,end)in enumerate(clk.source(a)):
        n=len(d);k=p[j]
        assert n>=7 and np.all(t==t[0]+32*np.arange(n))
        assert end==t[0]+32*n
        use=np.nonzero(t+154<=end)[0]
        np.testing.assert_array_equal(ids[i:i+k],pos+use)
        np.testing.assert_array_equal(d[:,y[j]],b[pos:pos+n])
        assert len(use)==k==n-4
        z=np.flatnonzero(t+205<=end)[-1]
        assert z==n-7
        np.testing.assert_array_equal(which[j],d[z])
        s=score[i:i+k]
        raw=np.cumsum(d[use]*s[:,None],axis=0)
        np.testing.assert_allclose(raw[[2,-1]],cert[:,j],atol=2.e-10,rtol=0)
        masks=np.stack([np.zeros(d.shape[1]),d[0],d[-1],d[z]])
        np.testing.assert_array_equal(split_max(raw[[2,-1],None,:]+factor*masks),prob[:,:,j])
        # Enumerate supported votes at each successive physical display tick.
        t0=t[0]
        h=np.searchsorted(t[use]+154,t0+32*np.arange(7,n+1),side='right')
        np.testing.assert_array_equal(h,np.arange(3,k+1))
        dec=split_max(raw[h-1])
        v=dict(panel=a['panel'],condition=a['condition'],phase=a['phase'],
               person=a['person'],session=a['session'],file=a['index'],trial=j,
               length=n,cue=d[:,y[j]].astype(float),path=dec[:,y[j]])
        if a['phase']=='Test':
            assert 0<=o[j]<d.shape[1]
            v.update(issued=d[:,o[j]].astype(float),logged=int(o[j]==y[j]))
        paths.append(v)
        pos+=n;i+=k
    assert len(paths)==len(y)and pos==len(b)and i==len(score)
    return paths


def summarize(a,horizon):
    items=[r['path']for r in a]
    z=curve(items,horizon-6)
    assert all(len(r['cue'])==len(r['path'])+6==r['length']for r in a)
    ok=(z['at_risk']>0)&(z['at_risk']<len(a))
    np.testing.assert_allclose(z['shift'][ok],
        ((1.-z['coverage'])*(z['earlier']-z['active']))[ok],rtol=0,atol=2.e-13)
    assert ((z['lower']<=z['frozen']+1.e-12)&(z['upper']>=z['frozen']-1.e-12)).all()
    np.testing.assert_allclose(z['frozen'][-1],np.mean([u[-1]for u in items]),atol=1.e-12)
    complete=z['at_risk']>0
    z['clock']=np.arange(7,horizon+1)
    z['n_commands']=np.full(len(complete),len(a))
    z['count']=complete.astype(int)
    z['frozen_supported']=np.where(complete,z['frozen'],np.nan)
    if 'logged'in a[0]:
        g=curve([np.full(len(u),r['logged'])for u,r in zip(items,a)],horizon-6)
        z.update(logged=g['frozen'],logged_active=g['active'],logged_shift=g['shift'])
    out=pd.DataFrame(z)
    rec=dict(actions=len(a),ticks=complete.sum(),fraction_ended=1-z['coverage'][complete].mean(),
       credit=z['frozen'][complete].mean(),remaining=z['active'][complete].mean(),
       shift=z['shift'][complete].mean(),width=(z['upper']-z['lower'])[complete].mean(),
       max_tick=horizon,last=z['frozen'][-1])
    if 'logged'in a[0]:
        rec.update(logged=g['frozen'][-1],logged_active=g['active'][complete].mean(),
            logged_shift=g['shift'][complete].mean())
    return rec,out


def match(a):
    t=pd.DataFrame([{k:v for k,v in r.items()if k not in ['cue','issued','path']}for r in a])
    assert t.groupby(['panel','person','session','condition','phase']).ngroups==1
    for what in ['cue']+(['issued']if 'issued'in a[0]else []):
        for lag,label in [(6,'tick'),(0,'last'),(7,'previous')]:
            r=matched([u[what]for u in a],lag)
            for col in ['ended','continuing','difference','pairs']:
                t[what+'_'+label+'_'+col]=r[col]
            if label!='tick':
                t[what+'_dd_'+label]=t[what+'_tick_difference']-r['difference']
    assert (t.cue_tick_pairs==t.cue_last_pairs).all()
    return t


def run(use_i=False):
    groups='I'if use_i else clk.PANELS
    save=SAVE/('transfer'if use_i else 'primary')
    save.mkdir(exist_ok=True,parents=True)
    suffix='_I'if use_i else ''
    focus=[('I','PB'),('I','CB')]if use_i else FOCUS
    sourcefile='S762/eeg_seal'if use_i else 'S761/seal'
    seals=pd.read_csv(ROOT/f'results/{sourcefile}.csv').set_index('panel')
    for g in groups:assert seal(g)==seals.loc[g].to_dict()
    if use_i:CAP['I']=int(pd.read_csv(ROOT/'results/S754/audit_I.csv').query("phase=='Test'").max_length.max())
    from terminal_access import included
    jobs=sum([included(g)for g in groups],[])
    people=defaultdict(list);visits=defaultdict(list)
    recon=[]
    with ProcessPoolExecutor(3)as pool:
        for cmds in pool.map(extract,jobs,chunksize=4):
            for r in cmds:
                key=(r['panel'],r['phase'],r['condition'],r['person'])
                people[key].append(r)
                visits[key+(r['session'],)].append(r)
                recon.append(dict(panel=key[0],condition=key[2],phase=key[1],actions=1,
                    votes=len(r['path'])+2,display_ticks=len(r['cue']),replayed=len(r['path'])))
    b=pd.DataFrame(recon).groupby(['panel','condition','phase'],as_index=False).sum()
    if not use_i:assert b.actions.sum()==6984
    tab(763,'rebuild'+suffix,b.to_dict('records'))
    recs=[];paths=[]
    mt=pd.concat([match(a)for a in visits.values()],ignore_index=True)
    for (g,ph,c,i),a in people.items():
        rec=dict(panel=g,phase=ph,condition=c,person=i)
        val,steps=summarize(a,CAP[g]if ph=='Test'else max(z['length']for z in a))
        recs.append(dict(**rec,**val));paths.append(steps.assign(**rec))
    perf=pd.DataFrame(recs);step=pd.concat(paths,ignore_index=True)
    for k,x in [('people',perf),('curves',step),('matches',mt)]:x.to_csv(save/(k+'.csv'),index=False)
    keys=['panel','phase','condition']
    z=step.groupby(keys+['clock'])
    series=z[['coverage','active','earlier','frozen','frozen_supported','shift','lower','upper',
           'logged','logged_active','logged_shift']].mean().join(z[['count','at_risk','n_commands']].sum())
    tab(763,'curve'+suffix,series.reset_index().to_dict('records'))
    tests=[];diag=[];levels=[]
    for (g,ph,c),q in perf.groupby(keys):
        here=mt[(mt.panel==g)&(mt.phase==ph)&(mt.condition==c)]
        assert len(here)==q.actions.sum()
        n=len(q)
        info=dict(panel=g,phase=ph,condition=c,actions=len(here),people=n)
        keep=here[here.cue_tick_pairs>0]
        levels.append(dict(**info,**q.drop(columns=keys+['actions','person']).mean().to_dict()))
        core=ph=='Test'and (g,c)in focus
        if core:
            tests.append(dict(**info,endpoint='all_minus_active',eligible=len(here),
                a=q.credit.mean(),b=q.remaining.mean(),**paired(q['shift'],763)))
        if ph!='Test':
            if not use_i:assert not len(keep)and np.max(abs(q['shift']))<1.e-12
            continue
        v=keep.groupby('person').mean(numeric_only=True)
        for name in ['cue','issued']:
            if not len(v):continue
            sr=dict(**info,endpoint=name,eligible=len(keep),available=len(v),pairs=keep[name+'_tick_pairs'].sum())
            for key in ['tick','last','previous']:
                for col in ['ended','continuing','difference']:
                    sr[key+'_'+col]=v[name+'_'+key+'_'+col].mean()
                if key!='tick':
                    sr['change_vs_'+key]=v[name+'_dd_'+key].mean()
                    sr['paired_'+key]=keep[name+'_dd_'+key].count()
            diag.append(sr)
            if core and name=='cue':
                tests.append(dict(**info,endpoint='stop_minus_ongoing',eligible=len(keep),
                    a=sr['tick_ended'],b=sr['tick_continuing'],**paired(v.cue_tick_difference,763)))
    assert len(tests)==2*len(focus)
    correct(tests)
    for key,x in [('primary',tests),('matched',diag),('performance',levels),
                  ('readout',[digest(list(save.glob('*.csv')))])]:
        tab(763,key+suffix,x)
    print(pd.DataFrame(tests).round(6).to_string(index=False))


if __name__=='__main__':run('I'in sys.argv)
