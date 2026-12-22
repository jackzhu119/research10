"""S217 paired legacy and synchronized evaluations without choosing window by score."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from eye_physiology import LEVELS,ROIS
from multisite_source import ROOT,sha
from schedule_transfer import old_new
from stats_common import describe,holm
from repeated_quota import predictions
from joint_replay import evaluate,FIELDS
from translation import train

def load_trials(folder):
    feats={};adj=[]
    for a in pd.read_csv(folder/'receipts.csv').itertuples():
        p=folder/a.file
        assert sha(p)==a.sha256
        k=(a.task,a.person,a.day)
        assert k not in feats
        with np.load(p) as v:
            y=v['y']
            assert len(y)==a.n and set(y)=={0,1}
            np.testing.assert_array_equal(v['levels'],LEVELS)
            np.testing.assert_array_equal(v['rois'],ROIS)
            ps=np.log(np.square(np.abs(v['spectrum'].astype(complex)[...,5:23])).sum(-1))
            b=ps[...,1]-ps[...,0]
            np.testing.assert_allclose(v['beta'],b[:,:,0],rtol=0,atol=1e-6)
            groups={'beta':v['beta'],'hgd':v['hgd'],'sym':b[:,:,1]}
            d={name+'_'+level:m[:-1,j] for name,m in groups.items() for j,level in enumerate(LEVELS)}
            d['old_active']=-v['old_contrast'][:-1,:3,0].mean(1)
            d['cue_active']=-v['beta'][:-1,1:4].mean(1)
            feats[k]={n:v[n] for n in ['old_pre','pre','old_task','task','digest','old_digest','y']}
            adj.append(pd.DataFrame(dict(task=a.task,person=a.person,day=a.day,padding=a.missing_time,
                  old=y[:-1],new=y[1:],position=np.arange(1,len(y))+int(len(y)==39),**d)))
    assert len(feats)==126
    return feats,pd.concat(adj,ignore_index=True)

def paired(t):
    variables=[f'{m}_{v}' for m in ['beta','hgd','sym'] for v in LEVELS]+['old_active','cue_active']
    common=t[t.task=='ME'].query('padding==0')[['person','day']].drop_duplicates()
    joined=t.merge(common,on=['person','day'],validate='many_to_one')
    sets=[('primary',t.query('padding==0')),('complete',t.query('padding!=2252')),('paired',joined)]
    for group,data in sets:
        for (task,p),x in data.groupby(['task','person']):
            for phase,b in [('all',x),('first',x[x.position%2==1]),('shifted',x[x.position%2==0])]:
                for name in variables:
                    if group!='primary' and phase!='all' and name not in ('beta_legacy','hgd_legacy','old_active','beta_off'):continue
                    u=old_new(b.old.to_numpy(),b.new.to_numpy(),b[name].to_numpy())
                    yield dict(task=task,person=p,subset=group,phase=phase,signal=name,**u)

def timing(t,private,dest):
    r=pd.DataFrame(paired(t));r.to_csv(private/'by_person.csv',index=False)
    q=r.groupby(['task','subset','phase','signal']).agg(people=('person','size'),n=('n','sum'),recover=('recovery','mean'),
       forecast=('actual','mean'),predicted=('donor','mean'),residual=('residual','mean'))
    original=pd.read_csv(ROOT/'results/S152/scores.csv').query('study=="EyeME" and subset=="main"')
    for a in original.itertuples():
        code=dict(beta='beta_legacy',active='old_active',transfer='hgd_legacy')[a.method]
        old=q.loc['ME','complete',a.position,code]
        np.testing.assert_allclose(old,[a.people,a.edges,a.recovery,a.forecast,a.expected,a.residual],atol=1e-10,rtol=0)
    q.to_csv(dest/'timing.csv')
    allrows=[]
    for (task,subset),b in r.groupby(['task','subset']):
        m=b[b.phase=='all'].pivot(index='person',columns='signal',values='recovery')
        a=b[(b.signal=='beta_off')&(b.phase=='first')].set_index('person')
        changes={'offset':m.beta_off-50,'off_minus_legacy':m.beta_off-m.beta_legacy,'cue5':m.beta_cue5-50,
             'forecast':a.actual-50,'residual':a.residual,'offset_hgd':m.hgd_off-50,
             'legacy':m.beta_legacy-50,'offset_sym':m.sym_off-50,'off_sym_minus_legacy':m.sym_off-m.sym_legacy,
             'active':m.cue_active-50,'last':m.beta_last-50,'pre':m.beta_pre-50,'off2':m.beta_off2-50}
        for j,(name,x) in enumerate(changes.items()):
            allrows.append(dict(task=task,subset=subset,measure=name,primary=subset=='primary' and j<6,**describe(x.to_numpy())))
    s=pd.DataFrame(allrows);u=s.primary
    assert u.sum()==12
    for c in ['p','sign_p']:s.loc[u,'holm_'+c]=holm(s.loc[u,c])
    s.to_csv(dest/'estimates.csv',index=False)
    print(s[u][['task','measure','n','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(5).to_string(index=False))

def forecasts(root,feats,private):
    quota=(20,20)
    for st,i in sorted({(st,i) for (st,i,d) in feats if d>1}):
        tr=feats[st,i,1];te=[(d,x) for (s,j,d),x in sorted(feats.items()) if j==i and s==st and d>1]
        for signal in ['task','pre','old_task','old_pre']:
            name='old_digest' if signal.startswith('old_') else 'digest'
            for d,x in te:
                if set(tr[name]).intersection(x[name]):raise ValueError('Repeated signal')
                np.testing.assert_array_equal(np.bincount(x['y']),quota)
            m=train(tr[signal],tr['y'],2)
            stem=f'{st}-{i:02}-{signal}'
            np.savez_compressed(private/(stem+'-fit.npz'),**vars(m.model),scale=m.a,G=m.G,
                center=m.center,held=m.held,fold=m.fold,y=tr['y'])
            raw=np.concatenate([m.predict(x[signal]) for d,x in te])
            data={}
            for j,(d,x) in enumerate(te):
                a=raw[40*j:40*(j+1)];data[f'r{j}']=a;data[f'y{j}']=x['y']
                for base in ['cal','previous']:
                    s,u,c=predictions(a,m.G,m.a,quota,base=='previous')
                    for key,v in s.items():data[f'{base}_{j}_{key}']=v
                    yield evaluate(x['y'],s,u,c,quota).assign(task=st,person=i,day=d,signal=signal,base=base,complete=len(tr['y'])==40)
            if st=='ME' and signal.startswith('old_'):
                with np.load(root/'s182'/f'EyeME-{i:02}-{signal[4:]}.npz') as check:
                    assert set(data)==set(check.files)
                    for key,val in data.items():np.testing.assert_allclose(val,check[key],rtol=0,atol=1e-10)
            np.savez_compressed(private/(stem+'.npz'),**data)

def sessions(root,feats,private,dest):
    b=pd.concat(forecasts(root,feats,private),ignore_index=True)
    b.to_csv(private/'sessions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    keys=['task','base','signal','method']
    z=b[b.complete];q=z.groupby(keys+['person'])[FIELDS].mean()
    out=q.groupby(keys).mean().join(z.groupby(keys).agg(people=('person','nunique'),n=('total','size')))
    original=pd.read_csv(ROOT/'results/S182/scores.csv').query('study=="EyeME"')
    for a in original.itertuples():
        v=out.loc['ME',a.base,'old_'+a.signal,a.method]
        np.testing.assert_allclose(v,[getattr(a,k) for k in out.columns],rtol=0,atol=1e-10)
    out.to_csv(dest/'sessions.csv')
    rows=[]
    for (task,base,method),m in q.unstack('signal').groupby(['task','base','method']):
        for measure in ['total','choice','accuracy','joint']:
            for other in ['old_task','pre']:
                x=m[(measure,'task')]-m[(measure,other)]
                rows.append(dict(task=task,base=base,method=method,measure=measure,against=other,**describe(x)))
    pd.DataFrame(rows).to_csv(dest/'differences.csv',index=False)
    print(out.reset_index().query('method in ("unary","joint") and base=="previous" and signal!="old_pre"')[keys+['people','n','accuracy','choice','total']].round(5).to_string(index=False))

def run(root,dest):
    private=root/'s217scores'
    for p in [private,dest]:p.mkdir(exist_ok=True,parents=True)
    feats,t=load_trials(root/'s217')
    timing(t,private,dest);sessions(root,feats,private,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
