"""S764. Conditional rankings, common calendar comparisons, and held-file value."""
from collections import defaultdict
from itertools import combinations
import sys
import numpy as np,pandas as pd
from clock_rank import (ROOT,BASE,tab,clk,HEADS,FOCUS,path,stamp,tasks,split_max,curve,digest)
from terminal_curve import answers,paired,correct,CAP
from layout_readout import rankauc,recall

ORDER=['auc','recall','active','frozen','horizon','final']
SAVE=BASE/'s764observed'


def observe(a):
    y,b,o=answers(a)
    with np.load(path(a))as z:
        assert z['heads'].tolist()==HEADS
        p=z['decisions'];n=z['count'];s=z['stream'];idx=z['index']
    assert len(y)==len(n)and n.sum()==s.shape[1]and sum(n-2)==p.shape[1]
    t=0;i=0
    for j,k in enumerate(n):
        u=b[idx[t:t+k]];v=s[:,t:t+k];credit=p[:,i:i+k-2,y[j]]
        hit=np.array([recall(u,h)for h in v])
        yield dict(u=u,v=v,hit=hit,credit=credit,action=int(y[j]==o[j]),file=a['index'])
        i+=k-2;t+=k


def stats(a,cap,utility_only=False):
    """All comparators use exactly the same held commands."""
    t=cap-6
    c=np.array([r['credit'].shape[-1]for r in a])
    h=int(c.max())
    assert h<=t
    p=np.arange(t)[None,:]<c[:,None];p0=p.sum(0)
    rank=np.concatenate([r['v']for r in a],axis=1)
    truth=np.concatenate([r['u']for r in a])
    paths=np.stack([r['credit'][:,np.minimum(np.arange(t),l-1)]for l,r in zip(c,a)])
    with np.errstate(invalid='ignore'):
        active=(paths*p[:,None,:]).sum(0)[:,:h]/p0[None,:h]
    full=paths.mean(0)
    for i in range(len(HEADS)):
        np.testing.assert_allclose(full[i,-1],np.mean([r['credit'][i,-1]for r in a]),atol=2.e-15)
    if utility_only:
        # Short files can have no observed target flashes. Keep every key.
        return dict(horizon=full.mean(1),final=full[:,-1]),None
    recall_mat=np.stack([r['hit']for r in a])
    assert np.isfinite(recall_mat).any(axis=0).all()
    out=dict(auc=np.array([rankauc(truth,h)[0]for h in rank]),
          recall=np.nanmean(recall_mat,axis=0),active=active.mean(1),
          frozen=full[:,:h].mean(1),horizon=full.mean(1),final=full[:,-1])
    return out,dict(active=active,frozen=full,
          low=(paths*p[:,None,:]).mean(0),empty=1-p.mean(0),
          logged=np.mean([r['action']for r in a]))


def pick(data):
    v=np.stack([data[k]for k in ORDER])
    assert np.isfinite(v).all()
    return dict(zip(ORDER,split_max(v)))


def compare_layout(sets,g,i):
    ref='RC'if g=='J'else 'CB'
    a,b=sets['PB'],sets[ref]
    h=min(a['active'].shape[1],b['active'].shape[1])
    for j,head in enumerate(HEADS):
        row=dict(panel=g,person=i,head=head,reference=ref,ticks=h,logged=a['logged']-b['logged'])
        for k in ['active','frozen']:
            x=a[k][j,:h].mean();y=b[k][j,:h].mean()
            row[k+'_pb']=x;row[k+'_ref']=y;row[k]=x-y
        row['delta']=row['frozen']-row['active']
        row['full']=np.mean(a['frozen'][j]-b['frozen'][j])
        row['bound_low']=np.mean(a['low'][j]-b['low'][j]-b['empty'])
        row['bound_high']=np.mean(a['low'][j]-b['low'][j]+a['empty'])
        assert row['bound_low']-1.e-12<=row['full']<=row['bound_high']+1.e-12
        yield row


def score(panels):
    transfer=panels=='I';suffix='_I'if transfer else ''
    if transfer:CAP['I']=int(pd.read_csv(ROOT/'results/S754/audit_I.csv').query("phase=='Test'").max_length.max())
    seals=pd.read_csv(ROOT/f'results/S764/seal{suffix}.csv').set_index('panel')
    for g in panels:
        q=stamp(g);q.pop('panel');assert q==seals.loc[g].to_dict()
    all_cases=defaultdict(list)
    for a in tasks(panels):
        key=a['panel'],a['condition'],a['person'],a['session']
        all_cases[key].extend(observe(a))
    paired_layouts=defaultdict(dict)
    metrics=[];switches=[];crossed=[];layouts=[]
    for (g,c,i,v),data in all_cases.items():
        raw=dict(panel=g,condition=c,person=i,session=v)
        res,x=stats(data,CAP[g])
        for m in [0,1,2,3]:
            u=curve([r['credit'][m]for r in data],CAP[g]-6)
            np.testing.assert_allclose(u['frozen'],x['frozen'][m],atol=1.e-12)
            np.testing.assert_allclose(u['active'][u['at_risk']>0],x['active'][m],atol=1.e-12)
        if g in 'JI':
            assert c not in paired_layouts[g,i]
            paired_layouts[g,i][c]=x
        prob=pick(res)
        for h,k in enumerate(HEADS):
            metrics.append(dict(**raw,head=k,commands=len(data),flashes=sum(len(r['u'])for r in data),
            missing_recall=sum(np.isnan(r['hit'][h])for r in data),
            **{label:w[h]for label,w in res.items()},
            **{'pick_'+label:w[h]for label,w in prob.items()}))
        for first,second in combinations(ORDER,2):
            t=prob[first];s=prob[second]
            switches.append(dict(**raw,earlier=first,later=second,changed=int((t!=s).any()),
                disjoint=int(t@s==0),first_tie=int(t.max()<1),second_tie=int(s.max()<1),
                frozen_gap=(s-t)@res['horizon'],final_gap=(s-t)@res['final']))
        # Uniform blend over tied validation winners, separately for each held file.
        ids=sorted({r['file']for r in data});assert len(ids)>=3
        for f in ids:
            other=[r for r in data if r['file']!=f]
            held=[r for r in data if r['file']==f]
            p=pick(stats(other,CAP[g])[0]);a=stats(held,CAP[g],True)[0]
            for sel in ORDER:
                q=p[sel];r=p['active']
                crossed.append(dict(**raw,file=f,commands=len(held),select=sel,changed=int((r!=q).any()),
                    disjoint=int(r@q==0),horizon=q@a['horizon'],final=q@a['final'],
                    diff=(q-r)@a['horizon'],diff_end=(q-r)@a['final']))
    for (g,i),bucket in paired_layouts.items():layouts.extend(compare_layout(bucket,g,i))
    results=[];save=SAVE/('transfer'if transfer else 'original')
    save.mkdir(exist_ok=True,parents=True)
    for name,m in [('layout',layouts),('markers',metrics),('switch',switches),('value',crossed)]:
        q=pd.DataFrame(m);q.to_csv(save/(name+'.csv'),index=False);results.append(q)
    design,md,flip,value=results
    focus=[('I','PB'),('I','CB')]if transfer else FOCUS
    summaries=[];diagnostics=[];tests=[]
    for (g,k),q in design.groupby(['panel','head']):
        x,y=q.active,q.frozen
        a=paired(q.delta,764)
        summaries.append(dict(panel=g,head=k,reference=q.reference.iloc[0],n=len(q),
            average_ticks=q.ticks.mean(),own_active=q.active_pb.mean(),control_active=q.active_ref.mean(),
            active=x.mean(),own_frozen=q.frozen_pb.mean(),control_frozen=q.frozen_ref.mean(),frozen=y.mean(),
            delta=q.delta.mean(),negative_to_positive=((x< -1.e-12)&(y>1.e-12)).sum(),
            positive_to_negative=((x>1.e-12)&(y< -1.e-12)).sum(),full=q.full.mean(),logged=q.logged.mean(),
            bound_low=q.bound_low.mean(),bound_high=q.bound_high.mean()))
        if k=='oas':
            tests.append(dict(panel=g,condition='PB_minus_'+q.reference.iloc[0],
               outcome='matched_layout',first=x.mean(),second=y.mean(),**a))
    for (g,c,m),q in value.groupby(['panel','condition','select']):
        means=q[['person','diff','diff_end','horizon','final']].copy()
        for k in ['diff','diff_end','horizon','final']:means[k]*=q.commands
        b=means.groupby('person').sum().div(q.groupby('person').commands.sum(),axis=0)
        diagnostics.append(dict(panel=g,condition=c,policy=m,n=len(b),files=len(q),
           commands=q.commands.sum(),changed=q.changed.sum(),disjoint=q.disjoint.sum(),
           **b.mean().to_dict()))
        if (g,c)in focus and m=='frozen':
            tests.append(dict(panel=g,condition=c,outcome='file_utility',
                 first=(b.horizon-b['diff']).mean(),second=b.horizon.mean(),**paired(b['diff'],764)))
    assert len(tests)==1+len(focus)
    correct(tests)
    cols=['panel','condition']
    d=md.groupby(cols+['head'],as_index=False).agg(dict(person='nunique',session='size',
         commands='sum',flashes='sum',missing_recall='sum',
         **{k:'mean'for k in ORDER+['pick_'+k for k in ORDER]})).rename(columns={'person':'people','session':'histories'})
    f=flip.groupby(cols+['earlier','later'],as_index=False).agg(dict(person='nunique',session='size',
        changed='sum',disjoint='sum',first_tie='sum',second_tie='sum',
        frozen_gap='mean',final_gap='mean')).rename(columns={'person':'people','session':'histories'})
    # Primary groups have one session each. For K the table above describes histories.
    for g,c in focus:
        a=d[(d.panel==g)&(d.condition==c)]
        assert len(a)==4 and (a.histories==a.people).all()
    for k,r in [('primary',tests),('layout',summaries),('rank',f.to_dict('records')),
                ('levels',d.to_dict('records')),('utility',diagnostics),('readout',[digest(list(save.glob('*.csv')))])]:
        tab(764,k+suffix,r)
    print(pd.DataFrame(tests).round(6).to_string(index=False))
    print(pd.DataFrame(summaries).round(4).to_string(index=False))
    print(f.groupby(['earlier','later'])[['histories','changed','disjoint']].sum().to_string())


if __name__=='__main__':score('I'if 'I'in sys.argv else clk.PANELS)
