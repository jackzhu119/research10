"""S753. Evaluate frozen choices with actual device log errors."""
from fractions import Fraction
from scipy.stats import binomtest
from review_offsets import (np,pd,ROOT,BASE,tab,digest,files,filename,seal,NAMES,big,won)
from device_score import truth
from rest_compare import holm

OUT=BASE/'s753results'


def case(item):
    job,packs=item
    g,i,v,c=job
    with np.load(filename(job))as z:
        o=z['issued'];q=z['assign'];p=z['pair']
        assert z['names'].tolist()==NAMES
        exact=z['exact']
    if g=='Won':
        a,y=truth(i)
        with np.load(won.name(i))as f:np.testing.assert_array_equal(o.ravel(),f['issued'])
    else:
        t=[big.read(f,True)for f in packs['Test']]
        np.testing.assert_array_equal(o,np.stack([a['action']for a in t]))
        y=o!=np.stack([a['cue']for a in t])
    h=y[:,:,None]&~y[:,None,:]
    for k in range(len(q)):
        for j,row in enumerate(exact[k]):
            val=[Fraction(x)for x in row]
            assert sum(val)==1
            np.testing.assert_array_equal([float(r)for r in val],q[k,j,1])
        for m,name in enumerate(NAMES):
            picks=q[k,:,m]
            assert picks.shape==y.shape
            got=(picks*y).sum(1)
            np.testing.assert_allclose(got+(picks*~y).sum(1),1)
            yield dict(panel=g,person=i,session=v,condition=c,window=big.MODES[k],risk=name,
                files=len(y),actions=y.size,errors=y.sum(),ceiling=y.any(1).sum(),
                caught=got.sum(),false_review=len(y)-got.sum(),pairs=h.sum(),wins=(p[k,:,m]*h).sum(),
                rate=got.mean())


def contrast(d):
    better=int((d>1e-12).sum());worse=int((d< -1e-12).sum())
    b=np.random.default_rng(753).choice(np.asarray(d),(20000,len(d))).mean(1)
    return dict(n=len(d),change=d.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975),
        better=better,worse=worse,same=len(d)-better-worse,
        p=binomtest(better,better+worse).pvalue if better+worse else 1.)


def run():
    assert seal()==pd.read_csv(ROOT/'results/S753/seal.csv').to_dict('records')[0]
    a=pd.DataFrame([s for item in files()for s in case(item)])
    OUT.mkdir(exist_ok=True)
    a.to_csv(OUT/'cases.csv',index=False)
    s=a[(a.risk=='aligned')&(a.window=='complete')]
    assert s.files.sum()==506 and s.actions.sum()==3252 and s.errors.sum()==464 and s.caught.sum()==166
    groups=[];main=[];additional=[];comparisons=[]
    for (g,c,w),b in a.groupby(['panel','condition','window']):
        avg=b.groupby(['person','risk']).rate.mean().unstack()
        assert len(avg)==dict(Won=54,K=5,M=21)[g]
        for name,r in b.groupby('risk'):
            totals=r.loc[:,'files':'wins'].sum().to_dict()
            p=r.groupby('person')[['pairs','wins']].sum().query('pairs>0')
            k=r.caught.sum();f=r.false_review.sum()
            groups.append(dict(panel=g,condition=c,window=w,method=name,n=len(avg),
                       **totals,people_with_pairs=len(p),within_auc=(p.wins/p.pairs).mean(),
                       yield_mean=avg[name].mean(),capture=k/r.errors.sum(),per_review=k/r.files.sum(),
                       ceiling_attained=k/r.ceiling.sum(),missed=r.errors.sum()-k,
                       max_harm_per_repair=k/f if f else np.nan))
            if name=='aligned':continue
            t=dict(panel=g,condition=c,window=w,comparison=name,aligned=avg.aligned.mean(),
                   control=avg[name].mean(),**contrast(avg.aligned-avg[name]))
            if g!='K'and w=='complete':
                if name=='rotation':main.append(t.copy())
                elif name in ('raw','surprisal','disagree'):additional.append(t.copy())
            t.pop('p');comparisons.append(t)
    assert len(main)==3 and len(additional)==9
    for q in (main,additional):
        for r,p in zip(q,holm([t['p']for t in q])):r['holm']=p
    for name,rows in [('primary',main),('comparators',additional),('performance',groups),
                      ('differences',comparisons),('readout',[digest([OUT/'cases.csv'])])]:
        tab(753,name,rows)
    print(pd.DataFrame(main+additional).round(6).to_string(index=False))
    print(pd.DataFrame(groups).query("method in ['aligned','rotation']")[
      ['panel','condition','window','method','caught','false_review','within_auc','max_harm_per_repair']].round(4).to_string(index=False))


if __name__=='__main__':run()
