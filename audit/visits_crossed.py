"""S643. Apply whole pre-task quiet trajectories to the same raw test scores."""
import json,sys
import numpy as np,pandas as pd
from visit_match import crossed,levels,estimate,weights
from bipolar_seal import MASKS,VIEWS,CHECK,digest
from first_order import ROOT,BASE,tab
from rest_compare import holm
from adjacency_source import transitions
from shu_predict import aggregate,key,seal,read,save
from shu_readout import eligibility,outcome

OUT=BASE/'s643cases'
MEASURES=['opposite','same','all','ba']
MODELS=['six','seven']


def lee():
    f=BASE/'s630carry'/'sealed.npz'
    assert digest(f)==pd.read_csv(ROOT/'results/S630/seal.csv').sha.item()
    with np.load(f)as z:u=dict(z)
    rank=np.flatnonzero([len(m)==6 for m in MASKS])
    log=pd.read_csv(ROOT/'results/S628/seal.csv').set_index('dataset')
    for d in [1,2]:
        paths=[BASE/'s628blind/base'/f'lee-{i:02d}-{d}-test.npz'for i in range(2,55)]
        assert aggregate(paths)==log.loc[f'Lee{d}_test',['files','size','sha256']].to_dict()
        for i,path in enumerate(paths):
            k=path.stem
            meta=json.loads((CHECK/(k+'.json')).read_text())
            file=VIEWS/'labels'/(k+'.npz')
            assert digest(file)==meta['truth']
            with np.load(file)as q:y=q['y'].astype(int)
            can=transitions(k,y)[0]
            diff=np.diff(y)!=0
            use=dict(all=can,opposite=can&diff,same=can&~diff)
            with np.load(path)as z:
                records={}
                for head,s,ix in [('six','mdm6',rank),('seven','mdm7',[0])]:
                    raw=z['zero'][2,ix]
                    quiet=u[f'proximal_{d}_{s}'][i]
                    np.testing.assert_allclose(z['ready'][2,ix],raw-quiet[:,None],atol=1.e-9)
                    records[head]=(raw,quiet)
            yield (i,d-1),dict(y=y,use=use,carry=d==2,**records)


def shu():
    seal()
    valid=eligibility(2)
    for d in [1,2,3]:
        for i in range(2,52):
            k=key(2,i,d)
            y,use,_=outcome(k)
            z=read(k)
            yield (i-2,d-1),dict(y=y,use=use,carry=valid[k],
                six=(z['masked_task'],z['masked_first']),seven=(z['intact_task'],z['intact_first']))


def evaluate(rec,model,donors):
    y=rec['y'];where=rec['use']
    assert set(y)=={0,1}and all(x.any()for x in where.values())
    signal=rec[model][0]
    n,b,m=donors.shape
    assert signal.shape==(m,len(y))
    shifts=np.vstack([donors.reshape(n*b,m),np.zeros(m)])
    correct=(signal[None,:,:]>shifts[:,:,None])==y
    both=correct[:,:,1:]&correct[:,:,:-1]
    out={h:both[:,:,ix].mean((1,2))for h,ix in where.items()}
    out['ba']=.5*sum(correct[:,:,y==a].mean((1,2))for a in (0,1))
    return out


def tensor(study):
    if study=='lee':n,b,it=53,2,lee()
    elif study=='shu':n,b,it=50,3,shu()
    else:raise ValueError('Study')
    subjects=dict(it)
    assert len(subjects)==n*b
    use=np.array([[subjects[i,t]['carry']for t in range(b)]for i in range(n)])
    assert not use[:,0].any()
    x=np.zeros((len(MODELS),len(MEASURES),n,n,b,b))
    zero=np.zeros((len(MODELS),len(MEASURES),n,b))
    for h,head in enumerate(MODELS):
        donors=np.stack([[subjects[i,t][head][1]for t in range(b)]for i in range(n)])
        for (i,t),q in subjects.items():
            a=evaluate(q,head,donors)
            for k,m in enumerate(MEASURES):
                x[h,k,i,:,t,:]=a[m][:-1].reshape(n,b)
                zero[h,k,i,t]=a[m][-1]
    assert np.isfinite(x).all()
    save(OUT/(study+'.npz'),table=x,zero=zero,carry=use)
    print('recorded',study,'people',n,'visits',b,'forward dates',int(use.sum()),flush=True)


def report():
    estimates=[];main=[];live=[]
    for ds,tag in enumerate(['lee','shu']):
        with np.load(OUT/(tag+'.npz'))as z:
            x=z['table'];zero=z['zero'];valid=z['carry']
        n,b=valid.shape
        a,p=weights(n,[643,ds])
        for h,head in enumerate(MODELS):
            for k,measure in enumerate(MEASURES):
                r=x[h,k]
                z=zero[h,k]
                t=crossed(r)
                info=dict(study=tag,sites=head,metric=measure,n=n,visits=b)
                d={}
                for name,g in t.items():
                    row=dict(**info,contrast=name,raw=z.mean(),**estimate(g,a,p))
                    d[name]=row['effect']
                    estimates.append(row)
                    if head=='six'and measure=='opposite'and name!='matched':
                        main.append(row)
                np.testing.assert_allclose(d['matched'],d['other_visit']+d['extra'],rtol=0,atol=1.e-13)
                forward=[]
                for i in range(n):
                    v=np.where(valid[i])[0]
                    if not len(v):continue
                    current=r[i,:,v,v].mean(0)
                    past=r[i,:,v,v-1].mean(0)
                    assert current.shape==past.shape==(n,)
                    diff=current-past
                    forward.append([current[i],past[i],z[i,v].mean(),diff[i],np.delete(diff,i).mean()])
                q=np.array(forward).mean(0)
                live.append(dict(**info,eligible_people=len(forward),updates=int(valid.sum()),
                    current=q[0],previous=q[1],raw=q[2],delta=q[3],peer_change=q[4],difference=q[3]-q[4]))
                if measure=='opposite'and head=='six':
                    if tag=='lee':
                        obs=pd.read_csv(ROOT/'results/S630/primary.csv').set_index('head').loc['mdm6']
                        ref=obs[['now','old']].to_numpy(float)
                    else:
                        obs=pd.read_csv(ROOT/'results/S633/primary.csv').query('head=="masked" and reference=="previous"').iloc[0]
                        ref=obs[['current','control']].to_numpy(float)
                    np.testing.assert_allclose(q[:2],ref,rtol=0,atol=1.e-10)
    assert len(main)==4
    for r,p in zip(main,holm([r['p']for r in main])):r['holm']=p
    tab(643,'primary',main);tab(643,'contrasts',estimates);tab(643,'forward',live)
    print(pd.DataFrame(main)[['study','contrast','own','peer','effect','lo','hi','p','holm']].round(6).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='score':report()
    else:tensor(sys.argv[1])
