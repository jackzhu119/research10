"""S753. Seal label-free device review assignments and matched rotation controls."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest
import device_alert as won
import external_alert as big
from command_review import support,review
from review_alignment import offsets,alternatives,review_probability,pair_probability

OUT=BASE/'s753forecasts'
NAMES=['aligned','rotation','raw','surprisal','disagree','blind','length','counts','uniform']


def files():
    return [(('Won',i,1,'RC'),None)for i in won.PEOPLE]+big.tasks()


def filename(job):
    return OUT/('%s-%02d-%02d-%s.npz'%job)


def seal():
    return digest([filename(k)for k,_ in files()])


def quadrature(rows):
    """Independent cross-check of all marginals, float Gauss-Legendre."""
    n=len(rows)
    x,w=np.polynomial.legendre.leggauss((n+1)//2)
    t=(x+1)[:,None]/2
    out=[]
    for i,u in enumerate(rows):
        q=np.ones((len(t),len(u)))
        for j,v in enumerate(rows):
            if j==i:continue
            a=np.sort(v)
            low=np.searchsorted(a,u,'left')
            high=np.searchsorted(a,u,'right')
            q*=(low+t*(high-low))/len(v)
        out.append(w@q.mean(1)/2)
    return np.array(out)


def assign(scores,action,items,counts,original):
    freq=np.stack([d.sum(0)for x,d in items])
    raw,loss=alternatives(scores,action)
    align=support(scores,action)
    rivals=1-review(scores)[np.arange(len(action)),action]
    base=np.stack([align,np.zeros_like(align),raw,loss,rivals,support(scores),
                   counts,support(freq,action),np.zeros_like(align)])
    q=review(base)
    np.testing.assert_array_equal(q[0],original)
    rows=[]
    max_error=0.
    for i,((h,d),o)in enumerate(zip(items,action)):
        v=offsets(h,d,int(o))
        assert len(h)==len(v)
        max_error=max(max_error,abs(v[0]-align[i]))
        np.testing.assert_allclose(v[0],align[i],atol=1.e-10,rtol=1.e-11)
        v[0]=align[i]   # keep original arithmetic and ties at zero
        rows.append(v)
    exact=review_probability(rows)
    q[1]=[float(p)for p in exact]
    eps=max(abs(quadrature(rows)-q[1]))
    assert eps<1.e-13
    np.testing.assert_allclose(q.sum(1),1,atol=1.e-14,rtol=0)
    diff=base[:,:,None]-base[:,None,:]
    pair=(diff>0)+.5*(diff==0);pair[1]=pair_probability(rows)
    np.testing.assert_allclose(pair+pair.transpose(0,2,1),1)
    rational=np.array([str(p)for p in exact])
    return base,q,pair,rational,np.concatenate(rows),[len(v)for v in rows],max_error,eps


def calc(item):
    job,pack=item
    g,i,v,c=job
    stages=[]
    if g=='Won':
        d,o,h=won.signals(i)
        s=np.einsum('nt,ntu->nu',h[0],d)
        runs=[]
        with np.load(won.name(i))as z:
            np.testing.assert_array_equal(z['issued'],o)
            for j in range(4):
                u=slice(j*7,(j+1)*7)
                runs.append(assign(s[u],o[u],list(zip(h[0,u],d[u])),np.full(7,180),z['plan'][0,2,j]))
                np.testing.assert_array_equal(runs[-1][0][[5,0,4]],z['risk'][0,[1,2,3],j])
        issued=o.reshape(4,7)
        stages.append(runs)
    else:
        train=[big.read(f,True)for f in pack['Train']]
        test=[big.read(f,False)for f in pack['Test']]
        issued=np.stack([a['action']for a in test])
        with np.load(big.filename(job))as f:z=dict(f)
        np.testing.assert_array_equal(issued,z['issued'])
        for mode in (0,1):
            def keep(a):return a['strict'] if mode else np.ones(len(a['x']),bool)
            x,y=[np.concatenate([a[t][keep(a)]for a in train])for t in ['x','y']]
            model=big.head(big.moments(x,y))
            runs=[]
            for j,a in enumerate(test):
                h=big.margin(model,a['x']);pairs=[]
                for w in range(6):
                    ok=(a['unit']==w)&keep(a)
                    pairs.append((h[ok],a['design'][ok]))
                s=np.stack([m@d for m,d in pairs])
                np.testing.assert_array_equal(s,z['evidence'][mode,j])
                runs.append(assign(s,issued[j],pairs,np.bincount(a['unit']),z['plans'][mode,0,j]))
                np.testing.assert_array_equal(runs[-1][0][[0,6,5,4,7]],z['risk'][mode,:5,j])
            stages.append(runs)
    def field(k):return np.array([[r[k]for r in runs]for runs in stages])
    sizes=field(5)
    trace=np.concatenate([r[4]for runs in stages for r in runs])
    assert sizes.sum()==len(trace)
    save(filename(job),names=NAMES,risk=field(0),assign=field(1),pair=field(2),exact=field(3),
         issued=issued,offset_risk=trace,offset_size=sizes)
    return [dict(panel=g,condition=c,window=big.MODES[k],visits=1,files=len(runs),
                actions=issued.size,supports=sizes[k].sum(),min_log_space=min(sum(np.log10(x))for x in sizes[k]),
                max_log_space=max(sum(np.log10(x))for x in sizes[k]),max_risk_error=field(6)[k].max(),
                max_probability_error=field(7)[k].max()) for k,runs in enumerate(stages)]


def main():
    big.confirm()
    assert big.seal()==pd.read_csv(ROOT/'results/S749/seal.csv').to_dict('records')[0]
    won.verified()
    assert won.seal()==pd.read_csv(ROOT/'results/S748/seal.csv').to_dict('records')[0]
    with ProcessPoolExecutor(3)as pool:
        a=pd.DataFrame([r for rows in pool.map(calc,files())for r in rows])
    z=a.groupby(['panel','condition','window'],as_index=False).agg(dict(visits='sum',files='sum',actions='sum',
              supports='sum',min_log_space='min',max_log_space='max',max_risk_error='max',max_probability_error='max'))
    assert z[z.window=='complete'].actions.sum()==3252
    tab(753,'coverage',z.to_dict('records'));tab(753,'seal',[seal()])
    print(z.to_string(index=False))


if __name__=='__main__':main()
