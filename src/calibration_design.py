"""S519. Conditional neutrality on observed schedules and newly drawn programs."""
import numpy as np
import pandas as pd
from first_order import BASE,tab
from fit_forecasts import previous,load
from priority_assignment import OUT as SIM,select
from uniform_panels import check,decompose,place,slots,prospective
from rotation_decomposition import save

OUT=BASE/'s519out'


def validate(z,a,p):
    """All possible target columns. Scores depend only on visible inputs."""
    n,m=a.shape
    j=np.argmax(a[:,:,None]==p[:,None,:],axis=2)
    scores=np.take_along_axis(z,j,1)
    A=scores[:,:,None]
    B=z[:,None,:]
    auc=(((A>B)+.5*(A==B)).sum(2)-.5)/(m-1)
    hit=(scores==z.max(1,keepdims=True))/(z==z.max(1,keepdims=True)).sum(1,keepdims=True)
    u=np.abs(auc.mean(1)-.5).max()
    w=np.abs(hit.mean(1)-1/m).max()
    if max(u,w)>1.e-12:raise ArithmeticError('posterior depends on display')
    return max(u,w)


def evaluate(p,ok,y,generated,prior=None):
    active=y[ok];views=p[ok]
    d,counts=check(views,active,28)
    c=slots(views,active)
    n,m=views.shape
    unique=np.unique(views,axis=0)
    first=np.tile(np.arange(m),(n,1))
    letters=views.copy()
    history=previous(p.ravel(),np.repeat(np.arange(len(p)),m)).reshape(p.shape)[ok]
    # One arbitrary nonlinear all-schedule comparator including future panels.
    lookup=(np.roll(p,-1,axis=0)[:,None,:]==p[:,:,None]).sum(2)[ok]
    nonlinear=(np.square((letters+1)*(first+2))%13)+lookup*history
    forecasts=[first,letters,history,nonlinear]
    if prior is not None:forecasts.append(prior)
    error=max(validate(z,active,views)for z in forecasts)
    if generated:
        assert d.min()==d.max()==25 and counts.min()==1 and counts.max()==2
    return dict(columns=m,issues=n,unique=len(unique),unique_sets=len(np.unique(np.sort(views,axis=1),axis=0)),
               min_display=d.min(),max_display=d.max(),can_cover=int(np.min(d)>=m),tight=int(d.min()>=m and d.max()<=2*m),
               smallest_load=counts.min(),largest_load=counts.max(),time_min=c.min(),time_max=c.max(),
               temporal=int(c.min()>=n//m and c.max()<=(n+m-1)//m),error=error)


def real(f):
    # No new label is paired with collected EEG. The projected assignment table is hypothetical.
    p=load('display',f)['code'].reshape(55,14)
    truth=load('answers',f)['target'].reshape(55,14)
    ok=truth.any(1)
    rng=np.random.default_rng([519,0,int(f)])
    table=np.full(p.shape,-1,int)
    table[ok]=decompose(p[ok],28,rng)
    with np.load(SIM/'sim'/f'{f:03d}.npz')as z:forecast=z['prediction']
    prior=np.take_along_axis(forecast,p.argsort(1).argsort(1),axis=1)[ok]
    initial=evaluate(p,ok,table,False,prior)
    actual=truth.sum(0)
    assert np.all((actual==3)|(actual==4))
    actual_symbols=np.bincount(p[truth],minlength=28)
    reordered=p.copy()
    reordered[ok]=place(table[ok],rng)
    permuted=evaluate(reordered,ok,table,False,prior=np.take_along_axis(forecast,
                           reordered.argsort(1).argsort(1),axis=1)[ok])
    assert permuted['temporal']
    a=dict(source='original_sets_and_order',file=f,**initial)
    b=dict(source='original_sets_new_order',file=f,**permuted)
    return [a,b],dict(slot_min=actual.min(),slot_max=actual.max(),min_target=actual_symbols.min(),
              max_target=actual_symbols.max(),file=f),dict(ordered=reordered,choices=table,positive=ok)


def run():
    OUT.mkdir(exist_ok=True)
    d=select()
    results=[];actual=[];saved={}
    for f in d[d.default].index:
        a,b,z=real(f)
        results.extend(a);actual.append(b)
        for k,v in z.items():saved[f'{f}_{k}']=v
    save(OUT/'prospective_examples.npz',**saved)
    for seed in range(1024):
        p,x,y=prospective(28,14,50,5,np.random.default_rng([519,1,seed]))
        r=evaluate(p,x,y,True)
        assert r['temporal']
        results.append(dict(source='new_programs',file=seed,**r))
    t=pd.DataFrame(results);original=pd.DataFrame(actual)
    original.to_csv(OUT/'actual_loads.csv',index=False);t.to_csv(OUT/'checks.csv.gz',index=False)
    tab(519,'observed',original.groupby(['slot_min','slot_max','min_target','max_target']).size().reset_index(name='files'))
    z=t.groupby('source').agg(schedules=('file','size'),target_rows=('issues','sum'),columns=('columns','sum'),
         min_unique_sets=('unique_sets','min'),min_occurrence=('min_display','min'),max_occurrence=('max_display','max'),
         guaranteed=('can_cover','sum'),tight=('tight','sum'),min_count=('smallest_load','min'),max_count=('largest_load','max'),
         slot_balanced=('temporal','sum'),min_position=('time_min','min'),max_position=('time_max','max'),
         max_error=('error','max')).reset_index()
    tab(519,'design',z);print(z.to_string(index=False))
    print(original[['min_target','max_target']].min().tolist(),original[['min_target','max_target']].max().tolist())


if __name__=='__main__':run()
