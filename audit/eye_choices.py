"""S751. Before the flashes, unrestricted keys. Afterward, allow absence."""
import numpy as np,pandas as pd,json
from gaze_forecast import (gs,mv,GRID,IDS,ALPHABET,OUT as PRIOR,BASE,ROOT,tab,save,
                           digest,name,seal as previous,TAGS,xy,simple,moments,margin,head)
from absent_choice import fit,log_distribution
from scipy.special import log_softmax

OUT=BASE/'s751plans'
MODELS=['chance','order','eye','eeg','joint']
EARLY=['pre','previous','aligned','current']


def path(i):return OUT/f'blind-{i:02d}.npz'


def seal():return digest([path(i)for i in IDS])


def evidence(i):
    et,ok,gaze=xy(i)
    f=mv.name(mv.CB,i,1,'cal')
    t=mv.load('onset',f)['t'].reshape(100,10)/300.
    code=mv.load('display',f)['code'].reshape(100,10)
    assert (t[1:,0]-t[:-1,-1]>1.5).all()
    pos=json.loads(GRID.read_text());grid=np.array([pos[k]for k in ALPHABET])
    eye,_,avail=simple(et,ok,gaze,t,code,grid)
    with np.load(name(i))as z:
        delta=z['timing'][0];s=z['scores']
        assert delta<.75 and z['names'].tolist()==TAGS
        np.testing.assert_array_equal(s[1],eye[50:])
        np.testing.assert_array_equal(z['eye'],avail[50:])
    # The first three estimates rank all 28 keys without using the list of ten.
    keys=np.tile(np.arange(len(grid)),(100,1))
    p,q,seen=simple(et,ok,gaze,t[:,[0]]+[-1.5,-.75],keys,grid)
    a,_,valid=simple(et+delta,ok,gaze,t[:,[0]]+[-.5,0.],keys,grid)
    b,_,_=simple(et,ok,gaze,t,keys,grid)
    np.testing.assert_array_equal(np.take_along_axis(b,code,axis=1),eye)
    full=np.stack([p,q,a,b])[:,50:]
    x=mv.load('wave',f)['x']
    y=mv.load('role',f)['y'][:500].astype(int)
    u=np.arange(len(x));r=np.empty(len(x))
    for j in range(5):
        test=(u//100)==j;train=(u[:500]//100)!=j
        r[test]=margin(head(moments(x[:500][train],y[train])),x[test])
    r[500:]=margin(head(moments(x[:500],y)),x[500:])
    r=r.reshape(100,10)
    np.testing.assert_allclose(r[50:],s[3],atol=1.e-11,rtol=0)
    return dict(pre=full,code=code[50:],seen=seen[50:],valid=valid[50:],history=s[0],
        x=np.stack([eye,np.broadcast_to(avail[:,None],eye.shape),r],axis=-1),y=y.reshape(50,10))


def main():
    assert previous()==pd.read_csv(ROOT/'results/S745/forecast.csv').to_dict('records')[0]
    gs.seal();mv.seal(mv.CB,True)
    packs={i:evidence(i)for i in IDS}
    checks=[]
    for arm in (0,1):
        train=IDS[arm::2];test=IDS[1-arm::2]
        assert not set(train)&set(test)
        x=np.concatenate([packs[i]['x'][:50]for i in train])
        y=np.concatenate([packs[i]['y']for i in train])
        cols=[(0,1),(2,),(0,1,2)]
        learned=[fit(x[:,:,q],y)for q in cols]
        for m,ww in zip(MODELS[2:],learned):
            checks.append(dict(arm=arm,model=m,train_people=len(train),test_people=len(test),
                    training=len(y),absent=int((y.sum(1)==0).sum()),constant=ww[0],
                    distance=ww[1]if m!='eeg'else 0,available=ww[2]if m!='eeg'else 0,
                    eeg=ww[-1]if m!='eye'else 0))
        for i in test:
            d=packs[i]
            h=d['history']+np.log(.9)
            chance=np.tile(np.log([.09]*10+[.1]),(50,1))
            known=log_softmax(np.column_stack([h,np.zeros(50)]),axis=1)
            v=[log_distribution(w,d['x'][50:,:,q])for w,q in zip(learned,cols)]
            lp=np.stack([chance,known,*v])
            np.testing.assert_allclose(np.exp(lp).sum(2),1.,rtol=0,atol=1.e-12)
            save(path(i),arm=arm,models=MODELS,early=EARLY,forecast=lp,
                 **{k:d[k]for k in ['pre','code','seen','valid']})
    tab(751,'calibration',checks)
    tab(751,'seal',[seal()]);print(seal())


if __name__=='__main__':main()
