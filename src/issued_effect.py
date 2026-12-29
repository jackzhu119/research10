"""S618. Independently score the sealed prefix choices on subsequent prompts."""
from issued_forecast import files,view,finish,pair_table,pd,np,BASE,ROOT,DEST,tab,hashfile
from rest_compare import assess,holm
from opportunity import binary_result

SAVE=BASE/'s618effects'


def read():
    check=pd.read_csv(ROOT/'results/S618/seal.csv')
    assert set(check['head'])=={hashfile(DEST/'head.csv')}
    assert set(check.choices)=={hashfile(DEST/'pairs.csv')}
    return pd.read_csv(DEST/'pairs.csv')


def verify():
    rows=[]
    for series,i,day,k,y,u,cut in files('full'):
        good=u>=0
        reduced=[binary_result(int(t),int(t==a),int(a>0))for t,a in zip(y[good],u[good])]
        assert np.array_equal(reduced,u[good])
        rows.append(dict(series=series,i=i,n=len(y),known=good.sum(),unknown=(~good).sum(),
           exact=int(np.sum(u[good]==reduced)),wrong=((u>0)&(u!=y)).sum(),none=(u==0).sum(),correct=(u==y).sum()))
    a=pd.DataFrame(rows)
    v=a.groupby('series').agg(people=('i','nunique'),runs=('i','count'),
         **{s:(s,'sum')for s in ['n','known','unknown','exact','wrong','none','correct']}).reset_index()
    assert v.n.sum()==69279+15020 and v.exact.sum()==v.n.sum()-1
    v['success']=v.correct/v.known
    v['precision']=v.correct/(v.correct+v.wrong)
    tab(618,'known',v)


def effect(p,z):
    x=z.set_index('key')
    for s in ['hits','wrong','timeout']:x[s]=x[s]/x.n
    x['issued']=1-x.timeout
    cols=['hits','wrong','issued']
    a=x.loc[p.a,cols].to_numpy()
    b=x.loc[p.b,cols].to_numpy()
    s=p.take_first.values[:,None]
    outcome=s*(a-b)
    assert np.max(abs(outcome[:,0]+outcome[:,1]-outcome[:,2]))<1.e-13
    avg=.5*(a+b)
    rows=p.copy()
    rows['conflict']=abs(p.take_first)
    for j,k in enumerate(cols):
        rows[k]=outcome[:,j]
        rows[k+'_selected_success']=avg[:,j]+.5*outcome[:,j]
        rows[k+'_selected_precision']=avg[:,j]-.5*outcome[:,j]
    # Assigned symmetric neutral choice when the rankings agree or cannot be distinguished.
    # The difference is zero whichever common rule is used there.
    rows['conflict_win']=(rows.hits>1.e-12).astype(int)
    rows['conflict_loss']=(rows.hits< -1.e-12).astype(int)
    return rows


def main():
    SAVE.mkdir(exist_ok=True)
    p=read()
    verify()
    before=pd.read_csv(DEST/'head.csv')
    after=view('tail')
    full=view('full')
    fields=['hits','wrong','timeout','n','unresolved']
    assert (before.key==after.key).all()and(before.key==full.key).all()
    np.testing.assert_array_equal(before[fields]+after[fields],full[fields])
    results=[];paired=[];summary=[];timing=[]
    measures=['hits','wrong','issued']
    for mode,g in p.groupby('sensitivity'):
        w=finish(full,mode)
        b=pair_table(w)
        assert (b[['series','i','a','b']].values==g[['series','i','a','b']].values).all()
        for series,x in b.groupby('series'):
            cases=x.comparison.value_counts()
            tally={k:int(cases.get(k,0))for k in ['same','reversal','success_tie','both_tie','precision_tie','undefined']}
            strict=x[x.comparison.isin(['same','reversal'])]
            total=x.comparison.eq('reversal').groupby(x.i).mean()
            subset=strict.comparison.eq('reversal').groupby(strict.i).mean()
            summary.append(dict(series=series,sensitivity=mode,pairs=len(x),people=len(total),any_reversal=(total>0).sum(),
                 unequal=len(strict),with_unequal=len(subset),rate=total.mean(),among_strict=subset.mean(),**tally))
        evals=effect(g,finish(after,mode))
        paired.append(evals)
        for subset,records in [('all',evals),('opposed',evals[evals.conflict>0])]:
            for name,v in records.groupby('series'):
                data=v.groupby('i')[measures].mean()
                for field in measures:
                    results.append(dict(series=name,sensitivity=mode,subset=subset,metric=field,pairs=len(v),
                          opposed=v.conflict.sum(),win=v.conflict_win.sum(),loss=v.conflict_loss.sum(),**assess(data[field],618)))
    t=pd.concat(paired,ignore_index=True)
    t.to_csv(SAVE/'pairs.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    tab(618,'ranking',summary)
    tab(618,'held',results)
    primary=[]
    base=t[t.sensitivity=='known']
    for ds,n in [('Stieger',62),('Forenzo',25),('Shin',10)]:
        q=base[base.series.str.startswith(ds)&base.series.str.endswith('-MI')]
        z=q.groupby(['series','i'])[measures+['conflict']].mean().groupby('i').mean()
        assert len(z)==n and q.series.nunique()==(1 if ds=='Shin'else 2)
        for col in measures:
            primary.append(dict(dataset=ds,metric=col,pairs=len(q),opposed=q.conflict.sum(),
               with_conflict=(z.conflict>0).sum(),person_opposed=z.conflict.mean(),**assess(z[col].values,618)))
    u=pd.DataFrame(primary)
    tab(618,'combined',u)
    a=u[u.metric=='hits'].copy()
    a['holm']=holm(a.p_sign.values)
    tab(618,'primary',a)
    print(a.round(6).to_string(index=False))
    f=pd.DataFrame(summary)
    print(f[f.sensitivity=='known'][['series','pairs','reversal','unequal','any_reversal','among_strict']].round(4).to_string(index=False))


if __name__=='__main__':main()
