"""S758. Primary EEG readout and separate channel-based device sensitivity."""
import sys
from collections import defaultdict
from fixed_layouts import (np,pd,BASE,ROOT,tab,OUT,PAIRS,CAPS,verify,seal,name,sequence,frame)
from layout_readout import truth,inputs,rankauc,compare,correct,digest,paired

SAVE=BASE/'s758read'
LOG=BASE/'s758logs'


def slices(g,cap,conditions):
    assert seal(g,OUT,'Test')==pd.read_csv(ROOT/f'results/S758/seal_{g}.csv').iloc[0].to_dict()
    cases=[];bits=defaultdict(list)
    for a in sequence(g,'Test'):
        c=a['condition'];i=a['person']
        if c not in conditions:continue
        y,b=truth(a)
        with np.load(name(a,OUT))as z:
            q=z['decision'];n=z['positions'];hs=z['head'].tolist();s=z['margins'];use=z['keep']
        assert np.min(n)>=cap
        v=inputs(a)
        m=v['mask'][use]
        y0=b[use]
        ix=v['trial'][use]
        np.testing.assert_array_equal(y0,m[np.arange(len(m)),y[ix]])
        score=np.vstack([s,m.sum(1)])
        for j,r in enumerate(y):
            z=ix==j
            tt=q[:,z,r]
            for k,head in enumerate(hs):
                bits[i,c,head].append(np.stack([y0[z],score[k,z]])[:,:cap])
                cases.append(dict(panel=g,person=i,condition=c,phase='Test',file=a['index'],command=j,head=head,
                   used=cap,available=int(z.sum()),mean_prefix=tt[k,:cap].mean(),
                   terminal=tt[k,cap-1],full=tt[k,-1],full_average=tt[k].mean()))
    a=pd.DataFrame(cases)
    t=a.groupby(['panel','phase','person','condition','head'],as_index=False)[
        ['mean_prefix','terminal','full','full_average','available']].mean()
    t['auc']=[rankauc(*np.concatenate(bits[d.person,d.condition,d.head],axis=1))[0]for d in t.itertuples()]
    return a,t


def main():
    SAVE.mkdir(exist_ok=True)
    tests=[];est=[];more=[]
    for g in ('L','A'):
        verify(g)
        for (p,q),k in zip(PAIRS[g],CAPS[g]):
            a,t=slices(g,k,(p,q))
            assert len(a[a['head']=='common'])==(660 if g=='L'else 936)
            a.to_csv(SAVE/(f'{g}-{p}.csv'),index=False)
            for head in t['head'].unique():
                s=t[t['head']==head]
                for cond,r in s.groupby('condition'):
                    est.append(dict(panel=g,comparison=p+' vs '+q,cap=k,condition=cond,head=head,n=len(r),
                             **r[['mean_prefix','terminal','full','full_average','available','auc']].mean().to_dict()))
                for metric in ['mean_prefix','terminal','full','auc']:
                    rec=dict(panel=g,cap=k,**compare(t,'Test',head,metric,p,q,758))
                    assert rec['n']==(11 if g=='L'else 13)
                    if metric=='mean_prefix'and head=='common':tests.append(rec.copy())
                    rec.pop('p')
                    more.append(rec)
    assert len(tests)==4
    correct(tests)
    for k,data in [('primary',tests),('performance',est),('comparisons',more),
                    ('readout',[digest(list(SAVE.glob('*.csv')))])]:tab(758,k,data)
    print(pd.DataFrame(tests).round(5).to_string(index=False))
    print(pd.DataFrame(more).query("head=='common' and metric!='mean_prefix'")[
       ['panel','cap','intervention','reference','metric','left','right','change','wins','losses']].round(5).to_string(index=False))


def secondary(g):
    from grid_states import OUT as states,summary
    summary(g)
    s=pd.read_csv(ROOT/f'results/S758/states_{g}.csv')
    a=s[s.phase=='Test']
    assert a.missing.sum()==a.starts_disagree.sum()==0
    mode='ordinary'if a.ordinary.sum()==a.actions.sum()else 'quotient'
    assert a[mode].sum()==a.actions.sum() and a[mode+'_all'].sum()==a.samples.sum()
    assert a.unusual.sum()==0
    if mode=='quotient':
        assert a.last_option.sum()>0 and a.last_option.sum()==a.off_grid.sum()
    z=[]
    for d in sequence(g,'Test'):
        x=frame(d);y,t=truth(d)
        assert x.valid.all()and x.override.eq(0).all()and x.selected_active.eq(0).all()
        u=inputs(d)
        np.testing.assert_array_equal(u['mask'][np.arange(len(t)),y[u['trial']]],t)
        step=np.unique(np.diff(u['tick'])[np.diff(u['trial'])==0])
        assert len(step)==1
        gap=np.diff(x['first'].values)-step[0]*x.exposures.values[:-1]
        assert gap.min()>0 and gap.max()==gap.min()
        with np.load(name(d,states))as f:
            q=f['first']
            np.testing.assert_array_equal(q[:,0]-1,x.code)
        for j,recorded in enumerate(x.code):
            z.append(dict(panel=g,condition=d['condition'],file=d['index'],person=d['person'],
               command=j,pause=gap[0]/256,flashes=x.exposures[j],duration=(step[0]*x.exposures[j]+gap[0])/256,
               choice=int(recorded==y[j])))
    LOG.mkdir(exist_ok=True)
    f=LOG/(g+'.csv')
    df=pd.DataFrame(z);df.to_csv(f,index=False)
    out=[]
    for c,b in df.groupby('condition'):
        t=b.groupby('person')[['choice','duration']].mean()
        out.append(dict(panel=g,condition=c,encoding=mode,sensitivity_only=int(mode!='ordinary'),
            n=len(t),commands=len(b),correct=b.choice.sum(),person_mean=t.choice.mean(),
            mean_cycle=t.duration.mean(),mean_correct_per_minute=(60*t.choice/t.duration).mean(),
            pause_min=b.pause.min(),pause_max=b.pause.max()))
    tab(758,'archive_'+g,out)
    tab(758,'archivehash_'+g,[digest([f])])
    print(pd.DataFrame(out).round(6).to_string(index=False))


if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:secondary(sys.argv[1])
