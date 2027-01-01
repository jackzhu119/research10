"""S766. Track first passage in prior strictly forward EEG score streams."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from scipy.special import softmax
from purged_train import BASE,ROOT,ALL,FROZEN,HEADS,path,files,save,tab
from purged_inputs import KEY
from evidence_rotation import split_max
from continuation import release

OUT=BASE/'s766stop'
MODELS=['oas','unit_oas','unit_diag','donor']


def seal():
    for group,key in [(KEY,'truth'),(FROZEN,'seal')]:
        assert files(group)==pd.read_csv(ROOT/f'results/S752/{key}.csv').to_dict('records')[0]


def one(job):
    # Read only masks from the separately keyed source and frozen predictions.
    with np.load(path(job,KEY))as z:d=z['design']
    n,h,p=d.shape
    assert p==36 and np.isin(d,[0,1]).all()and d.any(2).all()
    with np.load(path(job,FROZEN))as z:
        assert z['heads'].tolist()==HEADS
        x=np.concatenate((z['full'][:3],z['donor'][None])).reshape(4,n,h)
    s=(d[None]*x[:,:,:,None]).cumsum(2)
    t,ok=release(s[0])
    # Independent first passage check. Future suffixes may not affect release.
    cond=softmax(s[0],axis=2).max(2)>=.9
    np.testing.assert_array_equal(t,1+np.argmax(np.c_[cond[:,:-1],np.ones(n)],axis=1))
    np.testing.assert_array_equal(ok,cond.any(1))
    dec=split_max(s)
    for j,k in enumerate(t):
        stripped=d[j,:k]*x[0,j,:k,None]
        z=softmax(stripped.cumsum(axis=0),axis=-1).max(1)
        assert np.all(z[:-1]<.9)and (z[-1]>=.9 or k==h)
    save(path(job,OUT),labels=MODELS,lengths=t,crossed=ok,choice=dec)
    return dict(panel=job[0],histories=1,actions=n,ticks=h,evaluations=n*h,
                early=(t<h).sum(),crossed=ok.sum(),used=t.sum(),min_length=t.min(),
                latest=t.max(),sample=(n+4)//5)


def main():
    seal()
    with ProcessPoolExecutor(3)as pool:d=pd.DataFrame(list(pool.map(one,ALL)))
    assert len(d)==216 and d.actions.sum()==6426
    q=d.groupby('panel',as_index=False).agg(dict(histories='sum',actions='sum',ticks='max',
      evaluations='sum',early='sum',crossed='sum',used='sum',min_length='min',latest='max',sample='sum'))
    tab(766,'exposure',q.to_dict('records'))
    tab(766,'seal',[files(OUT)])
    print(q.to_string(index=False))


if __name__=='__main__':main()
