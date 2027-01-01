"""S748. Test against actual online mistakes, with one review per run."""
from device_alert import (BASE,ROOT,PEOPLE,seal,name,ALERTS,KINDS,path,PAIRED,fc,save,digest,
                         tab,review,np,pd)
from command_review import exact_tail
from rest_compare import holm
from scipy.stats import binomtest

OUT=BASE/'s748issued'
EPS=1.e-12


def truth(i):
    with np.load(path(('Won',i,1),PAIRED))as z:
        y=z['answer'];a=z['issued']
        assert np.array_equal(z['kinds'],KINDS)
        assert np.all(z['selectors'][2,0]==0)
    with np.load(name(i))as z:
        np.testing.assert_array_equal(a,z['issued'])
        assert z['names'].tolist()==ALERTS and z['heads'].tolist()==KINDS
        r=z['risk'];b=z['plan']
        np.testing.assert_array_equal(review(r),b)
    return r,(a!=y).reshape(4,7)


def rate(a):
    v=np.asarray(a)
    b=np.random.default_rng(748).choice(v,(20000,len(v))).mean(1)
    w=int(sum(v>EPS));l=int(sum(v< -EPS))
    return dict(n=len(v),change=v.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975),
                better=w,worse=l,same=len(v)-w-l,p=binomtest(w,w+l).pvalue if w+l else 1.)


def pair_auc(r,y):
    a=r[:,:,:,None];b=r[:,:,None,:]
    valid=y[:,:,:,None]&~y[:,:,None,:]
    n=valid.sum((1,2,3))
    hits=(((a>b)+.5*(a==b))*valid).sum((1,2,3))
    return np.mean(hits[n>0]/n[n>0]),int(sum(n>0)),int(n.sum())


def capture(r,y):
    n,q,w=r.shape
    flag=review(r);picked=(flag*y).sum(2);freq=y.mean(2)
    ref=(np.roll(flag,1,axis=2)*y).sum(2)
    au,m,pair=pair_auc(r,y)
    hits=y.sum(2);oracle=np.sum(hits>0)
    unique=int(np.sum((flag>0).sum(2)==1))
    value=picked.sum()
    if unique==n*q:
        prob=exact_tail(hits.ravel(),w,int(value))
        tail=float(prob)
    else:tail=np.nan
    assert np.isclose((flag*y).sum()+((1-flag)*y).sum(),y.sum())
    return dict(people=n,runs=n*q,commands=y.size,errors=int(y.sum()),available=oracle,
        alarms_unique=unique,caught=value,correct_reviewed=n*q-value,yield_per_review=picked.mean(),
        fraction_of_errors=value/y.sum(),random=freq.mean(),oracle=oracle/(n*q),
        shifted_capture=ref.sum(),within_auc=au,people_with_pairs=m,pairs=pair,random_tail=tail),picked.mean(1)


def main():
    assert fc.table(PAIRED)==pd.read_csv(ROOT/'results/S746/seal.csv').to_dict('records')
    assert seal()==pd.read_csv(ROOT/'results/S748/seal.csv').to_dict('records')[0]
    r,y=[np.stack(a)for a in zip(*map(truth,PEOPLE))]
    assert r.shape==(54,2,5,4,7)and y.shape==(54,4,7)and y.sum()==121
    np.testing.assert_array_equal(r[:,0,4],r[:,1,4])
    summary=[];contrasts=[];cases={};flags=[]
    for j,h in enumerate(KINDS):
        v={'random':y.mean((1,2))}
        for k,a in enumerate(ALERTS):
            if k==4 and j==1:continue
            state=r[:,j,k]
            res,z=capture(state,y)
            summary.append(dict(head=h if k<4 else 'none',risk=a,**res))
            v[a]=z;cases[h+'_'+a]=z
            if a in ('disagree','script'):
                assert np.all((state>=0)&(state<=1))
                flags.append(dict(head=h if k<4 else 'none',risk=a,commands=y.size,errors=int(y.sum()),
                         disagreed=state.sum(),true_positive=state[y].sum(),
                         false_positive=state[~y].sum(),true_negative=(1-state[~y]).sum(),
                         false_negative=(1-state[y]).sum()))
        if j==0:
            for a,b in [('early','random'),('full','random'),('issued','random'),('issued','full')]:
                contrasts.append(dict(risk=a,reference=b,review_yield=v[a].mean(),
                                      control=v[b].mean(),**rate(v[a]-v[b])))
    for s,p in zip(contrasts,holm([c['p']for c in contrasts])):s['holm']=p
    save(OUT/'user.npz',truth=y,**cases)
    tab(748,'primary',contrasts);tab(748,'review',summary)
    tab(748,'disagree',flags);tab(748,'readout',[digest(list(OUT.glob('*')))])
    print(pd.DataFrame(contrasts).round(5).to_string(index=False))
    print(pd.DataFrame(summary)[['head','risk','caught','correct_reviewed','available','yield_per_review',
           'fraction_of_errors','within_auc','shifted_capture','random_tail']].round(5).to_string(index=False))


if __name__=='__main__':main()
