"""S750. Assess matched copy decisions with a frozen, identical head."""
from itertools import combinations
from layout_hold import (np,pd,FOLDER,DESIGNS,IDS,LIMIT,data,verify,path,seal,BASE,ROOT,
                         save,tab,digest)
from layout_clock import actual,clock,expected
from design_pairs import evaluate
from rest_compare import holm
from scipy.stats import binomtest

OUT=BASE/'s750read'
EPS=1e-12


def one(i,g):
    d=data(i,g,1,True);a=d['design'];y=d['answer']
    with np.load(path(i,g))as z:
        score=z['scores'];pos=z['position'].item();w=z['weight'];b=z['bias']
    assert pos==d['run']-3
    np.testing.assert_allclose(score,d['x']@w+b,rtol=1e-11,atol=1e-10)
    size=DESIGNS[g];length=10*size
    pred=[];pairs=[];hits=[];mass=[]
    for u,s,c in zip(a,score,y):
        aligned,cyclic=clock(u,s)
        count,_=clock(u,u.sum(1))
        rank,rel=actual(aligned,int(c))
        plus=actual(cyclic,int(c))[0]
        control=actual(count,int(c))[0]
        ref=expected(u)
        alt=np.cumsum(s[:,None]*u,axis=0)
        fast=actual(alt,int(c))[0]
        assert np.array_equal(rank,fast)
        # Independent mask logic checks all pair counts for the actual key.
        from scipy.stats import norm
        diff=np.cumsum(u[:,[c]]!=u,axis=0)
        check=(norm.cdf(np.sqrt(diff)/2).sum(1)-.5)/35
        np.testing.assert_allclose(check,ref[:,c])
        pred.append([rank,plus,control,rel,ref[:,c],ref.mean(1)])
        out=evaluate(u,np.stack([s,u.sum(1)]))
        hits.append(out['hits'][:,:,c]);mass.append(out['mass'][:,c])
    stats=np.stack(pred)
    ac=stats.mean(0)
    num=np.sum(hits,axis=0);den=np.sum(mass,axis=0)
    auc=num/den[:,None]
    np.testing.assert_allclose(auc[2,1],.5)
    assert np.all(den>0)
    save(OUT/f'curve-{i:02}-{g}.npz',paths=stats,target=y,numerator=num,denom=den)
    def record(x,j):return x[j,:LIMIT].mean()
    vals=dict(person=i,design=g,position=pos,commands=len(a),first_seconds=(size-1)/8+.6,
       common=record(ac,0),common18=ac[0,17],one_cycle=ac[0,size-1],full=ac[0,-1],
       shifted=record(ac,1),size_only=record(ac,2),pair=record(ac,3),
       reference=record(ac,4),all_key_ref=record(ac,5),auc=auc[0,0],balanced=auc[1,0],same_size=auc[2,0],
       size_auc=auc[0,1],balanced_size_auc=auc[1,1],within_size_size_auc=auc[2,1],
       mass_retained=den[1]/den[0],same_size_retained=den[2]/den[0])
    return vals,y,w,b,ac


def compare(data,u,v,key):
    a,b=[data[data.design==j].set_index('person') for j in (u,v)]
    d=(a[key]-b[key]);j=a.position<b.position
    assert len(d)==11 and (a.position!=b.position).all()
    p=int(sum(d>EPS));q=int(sum(d< -EPS))
    boot=np.random.default_rng(750).choice(d.to_numpy(),(20000,len(d))).mean(1)
    return dict(a=u,b=v,metric=key,n=len(d),first=a[key].mean(),second=b[key].mean(),
       change=d.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),
       positive=p,negative=q,tied=len(d)-p-q,earlier=j.sum(),when_earlier=d[j].mean(),
       when_later=d[~j].mean(),p=binomtest(p,p+q).pvalue if p+q else 1.)


def main():
    verify()
    assert seal()==pd.read_csv(ROOT/'results/S750/seal.csv').to_dict('records')[0]
    rows=[];curves={c:[]for c in DESIGNS}
    for i in IDS:
        data=[one(i,c)for c in DESIGNS]
        assert {q[0]['position']for q in data}=={1,2,3}
        for j in [1,2,3]:
            for v in data[1:]:np.testing.assert_array_equal(v[j],data[0][j])
        for row,_,_,_,ac in data:
            rows.append(row);curves[row['design']].append(ac)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'users.csv',index=False)
    reports=[]
    for sample,d in [('all_copy',df),('published_online_roster',df[df.person!=5])]:
        for g,t in d.groupby('design'):
            reports.append(dict(roster=sample,design=g,people=len(t),commands=t.commands.sum(),
                                **t.loc[:,'first_seconds':].mean().to_dict()))
    contrasts=[compare(df,u,v,key)for u,v in combinations(DESIGNS,2)for key in ('common','balanced')]
    for v,p in zip(contrasts,holm([q['p']for q in contrasts])):v['holm']=p
    paths=[]
    for g,z in curves.items():
        for j,q in enumerate(np.mean(z,axis=0).T):
            paths.append(dict(design=g,flashes=j+1,seconds=j/8+.6,common=int(j<LIMIT),
                            credit=q[0],shift=q[1],size_only=q[2],pair=q[3],reference=q[4],all_keys=q[5]))
    tab(750,'design',reports);tab(750,'time',paths)
    tab(750,'primary',contrasts);tab(750,'readout',[digest(list(OUT.glob('*')))])
    print(pd.DataFrame(contrasts).round(5).to_string(index=False))
    print(pd.DataFrame(reports[:3]).round(5).to_string(index=False))


if __name__=='__main__':main()
