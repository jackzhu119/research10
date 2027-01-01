"""S756, fixed complete-file folds for calibration and S755 reproduction."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from eye_first import (items,OUT as PRIOR,seal as oldseal,extract,Screen,train,
                     margin,BASE,ROOT,tab,verify,digest,name,save,METHODS,review)
from evidence_rotation import split_max,path_and_rotation

OUT=BASE/'s756pred'
METHOD=['gaze','eeg','joint','eeg_rotated','joint_rotated','count','eeg_three',
        'joint_three','eeg_average','joint_average']


def fit(templates):
    y,x,t=[np.concatenate([r[k]for r in templates])for k in ['target','during','pre']]
    return Screen.fit(9,8,y,x,t),train(templates)


def held(a,grid,model):
    v=extract(a,False)
    h=margin(model,v['x']);q=grid.scores(v['pre'])
    previous=a['phase']=='Test'
    if previous:
        with np.load(name(a,PRIOR))as z:
            np.testing.assert_array_equal(z['centers'],grid.centers)
            np.testing.assert_array_equal(z['precision'],grid.precision)
            np.testing.assert_array_equal(z['scores'][0],q)
            old=z['predicted'];s=z['scores']
    plans=[];discrepancy=[];lengths=[];delta=0;ties=0;recheck=0
    for j,r in enumerate(q):
        mask=(v['j']==j)&v['keep']
        b=h[mask];d=v['m'][mask]
        assert np.all(v['t'][mask]+154<=v['times'].iloc[j].stop)
        n=len(b);lengths.append(n)
        assert n>=3 and (previous or n==164)
        paths,rot=path_and_rotation(b,d,r)
        u=np.stack([split_max(r),*paths[:,-1],*rot,split_max(d.sum(0)),*paths[:,2],*paths.mean(1)])
        plans.append(u)
        ties+=int(np.sum((u[:3]>0).sum(-1)>1))
        # Prefix at every step via multiplication by the lower triangular matrix.
        z=(np.tri(n)*b[None,:])@d
        g=np.stack([split_max(z),split_max(z+r)])
        discrepancy.append(np.max(abs(paths-g)))
        assert discrepancy[-1]==0
        if previous:
            for tag,w in [('eeg',b@d),('joint',b@d+r),('three',b[:3]@d[:3]),('jthree',b[:3]@d[:3]+r)]:
                np.testing.assert_array_equal(s[METHODS.index(tag),j],w)
                np.testing.assert_array_equal(review(w),old[METHODS.index(tag),j]);recheck+=1
            for ix,tag in zip([0,1,2,5,6,7],['gaze','eeg','joint','count','three','jthree']):
                delta+=int(not np.array_equal(old[METHODS.index(tag),j],u[ix]))
    scores=np.stack(plans)
    assert scores.shape==(len(q),len(METHOD),72)
    np.testing.assert_allclose(scores.sum(-1),1,rtol=0,atol=1.e-13)
    save(name(a,OUT),length=lengths,probability=scores,methods=METHOD)
    return dict(phase=a['phase'],condition=a['condition'],files=1,commands=len(q),rotations=sum(lengths),
                checked=recheck,tie_changes=delta,ties=ties,max_difference=max(discrepancy))


def worker(pair):
    i,pack=pair
    r=[]
    train_files=[extract(a,True)for a in pack['Train']]
    h=fit(train_files)
    for a in pack['Test']:
        assert all(a['sha256']!=b['sha256']for b in pack['Train'])
        r.append(held(a,*h))
    for k,a in enumerate(pack['Train']):
        source=[x for j,x in enumerate(train_files)if j!=k]
        assert all(a['sha256']!=b['sha256']for j,b in enumerate(pack['Train'])if j!=k)
        r.append(held(a,*fit(source)))
    return r


def seal():
    return digest([name(a,OUT)for _,d in items()for phase in ('Train','Test')for a in d[phase]])


def main():
    v=pd.read_csv(ROOT/'results/S755/seal.csv').iloc[0]
    assert oldseal()=={k:v[k]for k in ['files','size','sha256']}
    verify('H')
    with ProcessPoolExecutor(3)as pool:
        a=pd.DataFrame([t for r in pool.map(worker,items())for t in r])
    result=a.groupby(['phase','condition'],as_index=False).sum()
    assert result.commands.sum()==2232 and result.checked.sum()==1926*4
    tab(756,'checks',result.to_dict('records'));tab(756,'seal',[seal()])
    print(result.to_string(index=False))


if __name__=='__main__':main()
