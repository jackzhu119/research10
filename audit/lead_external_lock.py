"""S724, S727. No session-3 samples or labels are read in model fitting."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from lead_external import (OUT,ROOT,BASE,STUDY,sites,path,save,digest,tab,check)
from bipolar_choice import centered,choose,folds,refit
from flash_lda import head,moments
from spare_lock import strategy,models,arm
from temporal_folds import contact

PAIR=BASE/'s724heads'
THREE=BASE/'s727heads'


def data(i,j):
    with np.load(path(i,j))as z:
        assert tuple(z['sites'])==sites()
        return z['x'],z['y'],z['group'],z['tick']


def file(i,folder):
    return folder/f'{i:02d}.npz'


def project(x):
    a=centered(x)
    return (a-a.mean(1,keepdims=True)).reshape(len(x),-1)


def fit(i):
    rank=[];heads=[];order=None
    for j in [1,2]:
        x,y,c,t=data(i,j)
        f=folds(c,724)
        assert all(contact(np.zeros(len(c),int),t,s,308)[1]==0 for s in f)
        e,a,p=choose(x,y,c,plans=f)
        if order is None:order=e
        np.testing.assert_array_equal(order,e)
        h=[]
        for sites0 in e:
            w,b=refit(x[:,sites0],y)
            h.append(np.r_[w,b])
        rank.append(a.mean(0));heads.append(h)
        np.testing.assert_array_equal(p,arm.weights(rank[-1]))
        if j==1:
            st=strategy(e,rank[0],x,y,f)
    w,b=head(moments(project(x),y))
    save(file(i,PAIR),pairs=order,rank=rank,directions=heads,dense=np.r_[w,b])
    # Fits here use only the three specified sites of file 2 for each proposal.
    parms=models(x,y,st['triples'])
    save(file(i,THREE),**st,parameters=parms)
    return dict(people=1,site_pairs=len(order),calibration_fits=2*40*len(order),
                extensions=len(parms),three_fits=40*len(parms),second_ties=int((p>0).sum()>1),
                source_ties=int((arm.weights(rank[0])>0).sum()>1),
                changed=int(not np.allclose(st['probability'][0],st['probability'][1])))


def seal(dir):
    return digest([file(i,dir)for i in STUDY])


def verify():
    for n,dir in [(724,PAIR),(727,THREE)]:
        assert seal(dir)==pd.read_csv(ROOT/f'results/S{n}/seal.csv').to_dict('records')[0]


def main():
    check()
    with ProcessPoolExecutor(max_workers=3)as pool:
        r=[]
        for j,z in enumerate(pool.map(fit,STUDY)):
            r.append(z)
            if (j+1)%10==0:print('calibration',j+1,flush=True)
    s=pd.DataFrame(r).sum().to_dict()
    assert s['people']==42 and s['calibration_fits']==42*496*80
    tab(724,'training',[s])
    tab(724,'seal',[seal(PAIR)])
    tab(727,'seal',[seal(THREE)])
    verify()
    print(s)


if __name__=='__main__':main()
