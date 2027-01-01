"""S746 paired rank transitions, mistakes and observed selection concordance."""
from rank_ladder import (np,pd,fc,ALL,GROUPS,path,TEST,BASE,ROOT,OUT,STATS,POLICY,RANK,METRICS,
                         win,EPS,binomtest,holm,average,digest,tab,save)
from choice_ladder import credit

STAGES=[('cv_event','cv_command'),('cv_round','cv_command'),
        ('cv_event','pooled_auc'),('cv_command','pooled_auc'),
        ('cv_event','final'),('cv_command','final'),('pooled_auc','command_auc'),
        ('pooled_auc','cycle_auc'),('pooled_auc','target_recall'),('pooled_auc','exact_set'),
        ('pooled_auc','first'),('pooled_auc','prefix'),('pooled_auc','final'),
        ('command_auc','final'),('cycle_auc','final'),('target_recall','final'),
        ('exact_set','final'),('first','final'),('prefix','final')]


def transitions(base,names,maps,credits):
    tests=list(STAGES)
    for a in ('0','1'):
        for key in ['event','command']:
            maps['exposed_'+a+'_'+key]=names[(int(a),key)]
        tests.extend([(f'exposed_{a}_event',f'exposed_{a}_command'),
                      (f'exposed_{a}_event','final')])
    pairs=[]
    for source,target in tests:
        i=win(maps[source]);j=win(maps[target])
        a=average(*credits,i);b=average(*credits,j)
        d=b-a
        pairs.append(dict(**base,source=source,target=target,comparisons=1,
          first0=int(i==0),first1=int(i==1),tie_before=int(i==.5),
          last0=int(j==0),last1=int(j==1),tie_after=int(j==.5),
          reversed_01=int(i==0 and j==1),reversed_10=int(i==1 and j==0),
          same_strict=int(i==j and i!=.5),both_tie=int(i==j==.5),mixed_tie=int(abs(i-j)==.5),
          gained=np.maximum(d,0).sum(),lost=np.maximum(-d,0).sum(),commands=len(a),
          first_credit=a.mean(),last_credit=b.mean(),gain=d.mean()))
    return pairs


def load(job):
    g,i,v=job
    with np.load(path(job,OUT))as f:
        base=dict(panel=g,person=i,visit=v,arm=int(f['part']))
        board=f['metrics']
        assert f['names'].tolist()==POLICY and f['columns'].tolist()==METRICS
        mn=f['kinds'].tolist()
        v0=f['V'];q=f['Q'];a=f['choices'];y=f['answer'];actual=f['issued']
        cv=f['selectors']
    w=win(v0[2])
    assert w==cv[2,0]and len(y)==a.shape[1]
    maps=dict(zip(RANK,np.vstack([v0,board[:2].T])))
    variants={(j,k):np.where(np.arange(2)==j,q[l],v0[l])
              for j in range(2)for l,k in [(0,'event'),(2,'command')]}
    prob=a/a.sum(2,keepdims=True)
    forecast=dict(zip(POLICY,prob))
    forecast.update(grouped=average(*prob[:2],w),priority=average(*prob[-2:],w))
    credits={k:z[np.arange(len(y)),y]for k,z in forecast.items()}
    np.testing.assert_allclose([credits[k].mean()for k in POLICY],board[:,-1],atol=1e-14,rtol=0)
    rows=transitions(base,variants,maps,[credits['eeg0'],credits['eeg1']])
    data=dict(zip(POLICY,board))
    data.update(grouped=average(*board[:2],w),priority=average(*board[-2:],w))
    case=[]
    for name,z in data.items():
        alias=mn[int(name[-1])]if name.startswith(('eeg','joint'))else 'none'
        case.append(dict(**base,model=name,head=alias,commands=len(y),**dict(zip(METRICS,z))))
    ranking=[]
    for name,m in maps.items():
        ranking.append(dict(**base,endpoint=name,x0=m[0],x1=m[1],second=win(m)))
    paired=dict(**base,history=credits['selected'].mean(),eeg=credits['grouped'].mean(),
       joint=credits['priority'].mean(),commands=len(y))
    net=credits['priority']-credits['grouped']
    paired.update(delta=net.mean(),helped=np.maximum(net,0).sum(),hurt=np.maximum(-net,0).sum())
    online=[]
    if g=='Won':
        success=y==actual
        for k,t in forecast.items():
            s=credits[k]
            z=t[np.arange(len(y)),actual]
            same=z.sum();retained=s[success].sum();rescued=s[~success].sum()
            harmed=(1-s[success]).sum();miss=(1-s[~success]).sum()
            np.testing.assert_allclose(s.sum()-success.sum(),rescued-harmed,atol=1.e-11)
            online.append(dict(**base,model=k,commands=len(y),device=success.sum(),
               offline=s.sum(),agreement=same,both_correct=retained,recovered=rescued,
               spoiled=harmed,both_wrong=miss,same_error=z[~success].sum(),gain=(s-success).mean()))
    return case,ranking,paired,rows,online


def summary(d):
    z=np.asarray(d,float);n=len(z)
    w=int(sum(z>EPS));l=int(sum(z< -EPS))
    p=binomtest(w,w+l).pvalue if w+l else 1.
    b=np.random.default_rng(746).choice(z,(20000,n)).mean(1)
    return dict(n=n,mean=z.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975),
        higher=w,lower=l,tie=n-w-l,p=p)


def pairs(q):
    out=[]
    for arm in [0,1,-1]:
        for g in GROUPS:
            t=q[(q.panel==g)&((q.arm==arm)if arm!=-1 else True)]
            a=t.groupby('person').mean(numeric_only=True)
            out.append(dict(panel=g,subset=['primary','reverse','all'][arm],histories=len(t),
                    commands=t.commands.sum(),eeg=a.eeg.mean(),history=a.history.mean(),
                    joint=a.joint.mean(),helped=t.helped.sum(),hurt=t.hurt.sum(),**summary(a.delta)))
    for r,p in zip(out,holm([r['p']for r in out[:6]])):r['holm']=p
    for r in out[6:]:del r['p']
    return out


def main():
    assert fc.table(OUT)==pd.read_csv(ROOT/'results/S746/seal.csv').to_dict('records')
    records=list(map(load,ALL))
    STATS.mkdir(exist_ok=True)
    frames={}
    for j,k in enumerate(['metrics','ranking','primary','changes','online']):
        a=[t[j]for t in records]if j==2 else [q for t in records for q in t[j]]
        frames[k]=pd.DataFrame(a)
        frames[k].to_csv(STATS/(k+'.csv'),index=False)
    checks=[]
    for subset,arms in [('all',[0,1]),('primary',[0]),('reverse',[1])]:
        d=frames['metrics']
        for (g,m),a in d[d.arm.isin(arms)].groupby(['panel','model']):
            b=a.groupby('person').mean(numeric_only=True)
            checks.append(dict(panel=g,subset=subset,model=m,head=a['head'].iloc[0],people=len(b),
                        histories=len(a),commands=a.commands.sum(),**b[METRICS].mean().to_dict()))
    tab(746,'ladder',checks)
    result=pairs(frames['primary'])
    tab(746,'primary',result)
    rank=[]
    for (g,t),a in frames['ranking'].groupby(['panel','endpoint']):
        b=a.groupby('person').mean(numeric_only=True)
        rank.append(dict(panel=g,section=t,people=len(b),histories=len(a),m0=b.x0.mean(),m1=b.x1.mean(),
                     preferred=win([b.x0.mean(),b.x1.mean()]),first=(a.second==0).sum(),
                     second=(a.second==1).sum(),tied=(a.second==.5).sum()))
    tab(746,'rank',rank)
    changes=[];cost=[]
    for (g,s,t),a in frames['changes'].groupby(['panel','source','target']):
        sums=a.loc[:,'comparisons':'commands'].sum().to_dict()
        b=a.groupby('person').mean(numeric_only=True)
        assert sums['comparisons']==sum(sums[k]for k in ['reversed_01','reversed_10','both_tie','mixed_tie','same_strict'])
        u=summary(b.gain);u.pop('p')
        changes.append(dict(panel=g,source=s,target=t,**sums,previous=b.first_credit.mean(),
                            replacement=b.last_credit.mean(),**u))
        if t=='final'and s in ('pooled_auc','target_recall','exact_set','cv_event','cv_command'):
            assert (a.gain>=-EPS).all()
            cost.append(changes[-1])
    tab(746,'transitions',changes);tab(746,'descriptive',cost)
    trials=[]
    for m,a in frames['online'].groupby('model'):
        c=a.loc[:,'commands':'same_error'].sum().to_dict()
        assert c['commands']==1512 and c['device']==1391 and len(a)==54
        u=summary(a.gain);u.pop('p')
        trials.append(dict(model=m,**c,**u))
    tab(746,'online',trials)
    tab(746,'readout',[digest(list(STATS.glob('*')))])
    print(pd.DataFrame(result[:6]).round(5).to_string(index=False))
    print(pd.DataFrame(trials)[['model','offline','agreement','recovered','spoiled']].round(4).to_string(index=False))


if __name__=='__main__':main()
