"""Full integer cross-verification of the observed BCIAUT graph family."""
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from integer_contact import certificate
from first_order import BASE,ROOT,tab

OUT=BASE/'s562out'


def one(job):
    i,m,k,g=job
    q=certificate(g,m)
    t=q.pop('tally')
    vals={'n'+str(y)+'_'+str(x):a for y,row in enumerate(t)for x,a in enumerate(row)}
    return dict(graph_id=i,cycles=k,**q,**vals)


def run():
    d=pd.read_csv(BASE/'s560out/predictions.csv.gz')
    d=d[d.study=='bciaut']
    tasks={}
    for file,z in d.groupby('file'):
        with np.load(BASE/f's555out/inputs/{file:03d}.npz')as a:g=a['whole']
        for u in z.itertuples():
            code=u.graph_id
            if code not in tasks:tasks[code]=(code,int(u.options),int(u.cycles),g[u.block])
            else:np.testing.assert_array_equal(tasks[code][-1],g[u.block])
    assert len(tasks)==106
    with ProcessPoolExecutor(3)as pool:results=list(pool.map(one,tasks.values()))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(OUT/'tallies.csv',index=False)
    keep=[];total=Fraction()
    for u in results:
        i=u['graph_id']
        rate=Fraction(u['numerator'],u['denominator'])
        s=d[d.graph_id==i];total+=len(s)*rate
        keep.append(dict(graph_id=i,cycles=u['cycles'],decisions=len(s),histograms=u['histograms'],
                integer_mass_checked=int(sum(u['n'+str(y)+'_'+str(x)]for y in (0,1)for x in range(8))==u['cases']),
                exact=float(rate),error=max(abs(float(rate)-s.rate))))
    q=pd.DataFrame(keep)
    exact=total/len(d)
    assert q.integer_mass_checked.all()and len(d)==4900
    summary=q.groupby('cycles').agg(decisions=('decisions','sum'),graphs=('cycles','size'),
       checked=('integer_mass_checked','sum'),maximum_error=('error','max'),min_rate=('exact','min'),max_rate=('exact','max')).reset_index()
    tab(562,'check',summary)
    line=dict(graphs=len(q),decisions=len(d),mean=float(exact),maximum_error=q.error.max(),
              numerator=str(exact.numerator),denominator=str(exact.denominator),
              error_mean=float(exact)-d.rate.mean())
    tab(562,'exact',[line])
    print(line)


if __name__=='__main__':run()
