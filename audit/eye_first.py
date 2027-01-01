"""S755. Hybrid control with a native pretrial gaze window. Test prompts withheld."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter,defaultdict
from panel_clock import (BASE,ROOT,tab,name,rows,verify,signal,train,margin,
                         np,pd,EYE,digest,save)
from gaze_grid import Screen,position
from command_review import review

METHODS=['gaze','previous','early','without_flag','eeg','joint','count','three','jthree']
OUT=BASE/'s755forecasts'


def items():
    result=defaultdict(lambda:defaultdict(list))
    for a in rows('H'):result[a['person']][a['phase']].append(a)
    assert len(result)==16
    return [(i,dict(d))for i,d in result.items()]


def extract(a,fit):
    v=signal(a,fit);h=v['times']
    assert tuple(v['shape'])==(9,8)
    with np.load(name(a,EYE))as z:e=z['eye'];p=z['phase']
    before=[];early=[];alt=[];local=[]
    counts=Counter()
    for s in e:
        fresh=(np.diff(s[1:3],axis=1)!=0).any(0)
        for l in (0,1):
            good=s[0,1:]==l
            counts['at'+str(l)]+=int(good.sum())
            counts['changed'+str(l)]+=int((good&fresh).sum())
    for row in h.itertuples():
        k=row.first
        assert k==row.start
        assert p[k-129]!=1 and (p[k-128:k]==1).all()and p[k]==2
        assert (p[k-384:k-192]==(0 if row.trial==0 else 3)).all()
        before.append(position(e[:,:,k-128:k]))
        early.append(position(e[:,:,k-384:k-192]))
        alt.append(position(e[:,:,k-128:k],False))
        if fit:local.append(position(e[:,:,k:row.stop]))
    v.update(pre=np.stack(before),early=np.stack(early),alt=np.stack(alt),counter=counts)
    if fit:v['during']=np.stack(local)
    return v


def forecast(i,pack):
    calibration=[extract(a,True)for a in pack['Train']]
    model=train(calibration)
    y,x,t=[np.concatenate([r[k]for r in calibration])for k in ['target','during','pre']]
    grid=Screen.fit(9,8,y,x,t)
    counts=sum((v['counter']for v in calibration),Counter())
    n=len(y);m=0;bad=0;minimum=[];errors=[v['error']for v in calibration]
    for a in pack['Test']:
        v=extract(a,False)
        counts.update(v['counter'])
        s=margin(model,v['x'])
        pre=grid.scores(v['pre']);early=grid.scores(v['early']);alt=grid.scores(v['alt'])
        prev=np.concatenate([np.zeros_like(pre[:1]),pre[:-1]])
        values=[];freq=[];short=[];used=[]
        for j in range(len(pre)):
            mask=(v['j']==j)&v['keep']
            h=s[mask];d=v['m'][mask]
            assert len(h)>=3
            score=h@d
            np.testing.assert_allclose(score,(h[:,None]*d).sum(0),rtol=1.e-11,atol=1.e-10)
            values.append(score);freq.append(d.sum(0));short.append(h[:3]@d[:3]);used.append(len(h))
        values=np.stack(values);short=np.stack(short)
        scores=np.stack([pre,prev,early,alt,values,values+pre,np.stack(freq),short,short+pre])
        credit=review(scores)
        assert scores.shape==(len(METHODS),len(pre),72)
        missing=np.isnan(v['pre'][:,0])
        assert (credit[0,missing]==1/72).all()
        bad+=int(missing.sum());m+=len(pre);minimum.extend(used);errors.append(v['error'])
        save(name(a,OUT),methods=METHODS,missing=missing,predicted=credit,scores=scores,
             evidence_count=used,centers=grid.centers,precision=grid.precision)
    return dict(trained=n,applications=m,missing=bad,minimum=min(minimum),maximum=max(minimum),
            discrepancy=max(errors),**counts)


def seal():
    return digest([name(a,OUT)for i,t in items()for a in t['Test']])


def main():
    verify('H')
    with ProcessPoolExecutor(3)as pool:
        result=pd.DataFrame(list(pool.map(worker,items())))
    z=result.sum().to_dict()
    z.update(minimum=result.minimum.min(),maximum=result.maximum.max(),discrepancy=result.discrepancy.max(),
             n=len(result),**seal())
    assert z['trained']==306 and z['applications']==1926 and z['files']==321
    assert z['changed0']==17 and z['changed1']==1253135
    tab(755,'seal',[z]);print(z)


def worker(q):return forecast(*q)


if __name__=='__main__':main()
