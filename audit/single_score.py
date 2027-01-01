"""S744. Recorded checks after proposals are frozen for all sessions."""
import numpy as np
import pandas as pd
import shuffled_groups as multi
import shuffled_score as score
import single_groups as single
from single_groups import BASE,ROOT,au,mv,digest,tab
from tree_units import fixed_units
from temporal_folds import contact
from waveform_groups import plan

OUT=BASE/'s744readout'


def original(g,file):
    if g=='bciaut':
        with np.load(au.KEYS/file)as z:
            r=z['test_block'].astype(int);t=z['test_clock'].astype(int)
        assert np.array_equal(r,np.repeat(np.arange(50),len(t)//50))
        return r,t,350,r.copy()
    assert g=='celik'
    with np.load(mv.STORE/'onset'/file)as z:t=z['t'].astype(int)
    return np.zeros(len(t),int),t,360,np.arange(len(t))//10


def geometry(g,j,r,t,w,y,idx,pack,main):
    _,length=np.unique(y,return_counts=True)
    nr=len(y);k=len(length)
    same=y[1:]==y[:-1];run=r[1:]==r[:-1];gap=np.diff(t)
    assert same.sum()==nr-k and (gap[run]>0).all() and (run[same]).all()
    assert np.sum(~run)+1==len(np.unique(r))
    full=run&(gap<w);half=run&(2*gap<=w)
    ok_full=int(np.array_equal(full,same));ok_half=int(np.array_equal(half,same))
    gt=y[idx];pred=pack['lag_group']
    right=int(np.count_nonzero(score.table(gt,pred))==k)
    counts=dict(panel=g,main=main,records=1,units=k,same=same.sum(),split_at_full=(same&~full).sum(),
        merge_at_full=(~same&full).sum(),split_at_half=(same&~half).sum(),merge_at_half=(~same&half).sum(),
        full_equal=ok_full,half_equal=ok_half,lag_equal=right,half_TP=ok_half*right,
        half_FP=ok_half*(1-right),half_FN=(1-ok_half)*right,half_TN=(1-ok_half)*(1-right))
    if g in multi.fr.SETS:
        rep=same&(np.arange(1,nr)%12==0)
        counts.update(repetition_links=rep.sum(),repetition_breaks_at_full=(rep&~full).sum(),
                      repetition_breaks_at_half=(rep&~half).sum())
    counts.update(longest_within=(gap[same]/w).max(),shortest_between=(gap[run&~same]/w).min()
                  if (run&~same).any()else np.nan)
    structural=[]
    if np.ptp(length)==0:
        m=int(length[0])
        for method in ['lag','sync']:
            a=pack[method+'_group']
            tested=fixed_units(pack[method+'_edges'],m)
            for name,z in [('size',a if np.all(np.bincount(a)==m)else None),('tree',tested)]:
                exact=bad_units=bad_folds=links=0
                if z is not None:
                    assert len(np.unique(z))==k and np.all(np.bincount(z)==m)
                    if name=='size':
                        assert tested is not None and np.count_nonzero(score.table(z,tested))==k
                    c=score.table(gt,z)>0
                    bad_units=int((c.sum(1)!=1).sum())
                    exact=int(bad_units==0)
                    fold=np.empty(nr,int);fold[idx]=plan(z,5)
                    bad_folds=int(((score.table(y,fold)>0).sum(1)>1).sum())
                    links=contact(r,t,fold,w)[1]
                structural.append(dict(panel=g,main=main,rule=name,affinity=method,
                        eligible=1,abstain=int(z is None),correct=exact,wrong=int(z is not None)-exact,
                        misgrouped_units=bad_units,cut_units=bad_folds,cross_pairs=links))
    return counts,structural


def profiles():
    a=[];b=[]
    for old,reader in [(multi,score.original),(single,original)]:
        for j,(g,f,i,_)in enumerate(old.sources()):
            r,t,w,y=reader(g,f)
            idx=old.permutation(j,len(y))
            main=int(multi.fr.main_cohort(g,i)if g in multi.fr.SETS else 1)
            with np.load(old.path(j))as z:v,u=geometry(g,j,r,t,w,y,idx,z,main)
            a.append(v);b.extend(u)
    assert len(a)==269
    for tag,rows,keys in [('geometry',a,['panel']),('structure',b,['panel','affinity','rule'])]:
        df=pd.DataFrame(rows)
        df.to_csv(OUT/(tag+'.csv'),index=False)
        df=pd.concat([df[df.main==1],df[(df.panel=='dry')&(df.main==0)].assign(panel='dry_secondary')])
        gp=df.drop(columns=['main']).groupby(keys)
        combine={k:'max' if k=='longest_within'else 'min'if k=='shortest_between'else
                 (lambda s:s.sum(min_count=1)) for k in df if k not in keys+['main']}
        v=gp.agg(combine).reset_index()
        tab(744,tag,v.to_dict('records'))
        print(v.to_string(index=False)if tag=='geometry'else v.query('affinity=="lag"').to_string(index=False))


def main():
    for src,num in [(multi,742),(single,744)]:
        assert src.seal()==pd.read_csv(ROOT/f'results/S{num}/seal.csv').to_dict('records')
        src.check_inputs()
    au.check('keys')
    df=pd.DataFrame([r for j,t in enumerate(single.sources())
                     for r in score.evaluate(j,t,original,single.permutation,single.path,OUT)])
    assert len(df)==118*4 and df.primary.eq(1).all()
    df.to_csv(OUT/'records.csv',index=False)
    main=[score.evidence(df,g,744)for g in single.STUDIES]
    for a,p in zip(main,score.holm([v['p']for v in main])):a['holm']=p
    tab(744,'primary',main)
    cols=list(df.loc[:,'recordings':'clean'].columns)
    groups=[]
    for (g,h),a in df.groupby(['panel','method']):
        groups.append(dict(panel=g,method=h,people=a.person.nunique(),**a[cols].sum().to_dict(),
                           smallest_fold=a.min_rows.min(),largest_fold=a.max_rows.max()))
    tab(744,'validation',groups)
    print(pd.DataFrame(main).to_string(index=False))
    print(pd.DataFrame(groups).to_string(index=False))
    profiles()
    tab(744,'readout',[digest(list(OUT.glob('*')))])


if __name__=='__main__':main()
