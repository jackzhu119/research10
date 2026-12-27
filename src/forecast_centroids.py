"""S537 exact chance predictions for the S535 and S536 folds."""
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from native_pair_bias import OUT as REF,DESIGN,design
from swap_training import OUT as MATCH
from centroid_null import kernel,gram,weights,chance
from typing_packets import digest
from rotation_decomposition import save

OUT=BASE/'s537out'
GRID=np.ceil(np.arange(-4,13)*256/20).astype(int)
MODES=['event','component','purged','matched']
CASE=['baseline','post','independent']


def panels(row):
    f=f"{row['index']:03d}.npz"
    with np.load(DESIGN/'physical'/f)as z:
        t=z['t'];y=z['y'];order=np.argsort(z['rank'])
    assert (np.diff(t,axis=1)==64).all()
    with np.load(REF/'learn'/f)as z:
        part=z['part'][order];block=z['block'][order]
        real=z['x'][order].reshape(-1,12,8).mean(1)
        np.testing.assert_array_equal(y.ravel(),z['y'][order])
    with np.load(MATCH/'scores'/f)as z:masks=z['sub'][:2,:,order]
    return t,y,real,part,block,masks


def contrasts(y,part,block,masks,mode):
    tag=block if mode=='component'else part
    R=np.arange(y.size).reshape(y.shape)
    for f in np.unique(tag):
        held=tag==f
        train=~held if mode in ('event','component')else masks[int(mode=='matched'),f]
        assert not (train&held).any()
        w=weights(y.ravel(),train).reshape(y.shape)
        a=[];b=[]
        for g,r in enumerate(R):
            pos=r[y[g]&held[r]];neg=r[~y[g]&held[r]]
            a.append(np.repeat(pos,len(neg)));b.append(np.tile(neg,len(pos)))
        i=np.concatenate(a);j=np.concatenate(b)
        if len(i):yield f,w,i,j


def moments(t):
    a=gram(t[0],kernel(GRID,True));b=gram(t[0],kernel(GRID,False))
    return [a,b,np.diag(a.diagonal())]


def check():
    for q,path in [(535,REF),(536,MATCH)]:
        assert digest(list((path/'scores').glob('*.npz')))==pd.read_csv(ROOT/f'results/S{q}/seal.csv').iloc[0].to_dict()


def forecast():
    check()
    results=[]
    for r in design():
        t,y,x,part,block,masks=panels(r)
        matrices=moments(t)
        pack={}
        for name in MODES:
            num=0;credit=np.zeros(3)
            for f,w,i,j in contrasts(y,part,block,masks,name):
                pred=np.array([chance(G,w,i,j,7)for G in matrices])
                pack[f'{name}{f}']=pred
                credit+=pred.sum(1);num+=len(i)
            for key,value in zip(CASE,credit/num):
                results.append(dict(task=r['task'],person=r['person'],mode=name,feature=key,pairs=num,expected=value))
        save(OUT/'forecast'/f"{r['index']:03d}.npz",**pack)
    table=pd.DataFrame(results)
    table.to_csv(OUT/'forecast.csv',index=False)
    tab(537,'forecast',table.groupby(['task','mode','feature']).agg(people=('person','size'),pairs=('pairs','sum'),
        null_auc=('expected','mean'),minimum=('expected','min'),maximum=('expected','max')).reset_index())
    tab(537,'covariance',[dict(feature=mode,step=h,samples=h*64,value=z,normalized=z/G[0,0])
                             for mode,G in zip(CASE,matrices)for h,z in enumerate(G[0,:5])])
    q=digest(list((OUT/'forecast').glob('*.npz'))+[OUT/'forecast.csv'])
    tab(537,'seal',[q]);print(q)


if __name__=='__main__':forecast()
