"""Literal large-design replay for S560. Deliberately no combinatorial solver."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import ROOT,BASE,tab
from typing_packets import digest

SOURCE=BASE/'s560out'
OUT=BASE/'s561out'
DRAWS=131072


def simulate(d,m,g,seed,ordered,n=DRAWS):
    """Every draw generates every occurrence and every held panel."""
    b=d*m;k=len(g)//b
    rng=np.random.default_rng(seed)
    totals=np.zeros(4);nrows=0
    for start in range(0,n,2048):
        w=min(n-start,2048)
        template=np.broadcast_to(np.arange(k*b).reshape(k,b),(w,k,b))
        if ordered:
            layout=rng.permuted(template,axis=2)
        else:
            layout=rng.permuted(template.reshape(w,-1),axis=1).reshape(w,k,b)
        draw=rng.integers(k,size=(w,b))
        selected=layout[np.arange(w)[:,None],draw,np.arange(b)]
        # Knowing only training positives suffices for the fixed probe.
        # The first option of each axis is true by permutation symmetry.
        remaining=layout[:,:,::m][np.arange(k)[None,:,None]!=draw[:,None,::m]]
        remaining=remaining.reshape(w,d*(k-1))
        if (remaining[:,None,:]==selected[:,:,None]).any():raise ValueError('held role exposed')
        touch=g[selected[:,:,None],remaining[:,None,:]].any(2).reshape(w,d,m)
        choice=(~touch)
        winners=(choice==choice.max(2,keepdims=True))
        credit=(winners[:,:,0]/winners.sum(2)).prod(1)
        nrows+=w
        totals+=[credit.sum(),credit@credit,touch[:,:,0].sum()/d,touch[:,:,1:].sum()/(d*(m-1))]
    mean,square,p,q=totals/nrows
    return dict(credit=mean,variance=(square-mean**2)*nrows/(nrows-1),pos=p,neg=q,draws=nrows)


def replay(task):
    i,d,m,g=task
    k=len(g)//(d*m)
    return [dict(graph_id=i,mode='rotation'if mode else'complete',
       **simulate(d,m,g,[561,d,m,k,i,int(mode)],mode))for mode in [True,False]]


def run():
    data=pd.read_csv(SOURCE/'predictions.csv.gz')
    assert not data.duplicated(['study','file','block']).any()
    todo={}
    for n in [555,556]:
        folder=BASE/f's{n}out'
        assert digest(list((folder/'inputs').glob('*.npz'))+[folder/'expected.csv'])==pd.read_csv(ROOT/f'results/S{n}/seal.csv').iloc[0].to_dict()
        subset=data[(data.study=='bciaut')if n==555 else(data.study!='bciaut')]
        for f,a in subset.groupby('file'):
            with np.load(folder/'inputs'/f'{f:03d}.npz')as z:edges=z['whole']
            for r in a.itertuples():
                job=(r.graph_id,r.axes,r.options,edges[r.block])
                if r.graph_id in todo:np.testing.assert_array_equal(todo[r.graph_id][-1],job[-1])
                todo[r.graph_id]=job
    assert len(todo)==108
    rows=[]
    with ProcessPoolExecutor(3)as pool:
        for j,values in enumerate(pool.map(replay,todo.values()),1):
            rows.extend(values)
            if j%20==0:print('literal',j,flush=True)
    v=pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    v.to_csv(OUT/'replications.csv',index=False)
    rows=[]
    for tag,h in data.groupby('study'):
        r=h.groupby('graph_id').agg(decisions=('file','size'),predicted=('rate','first'),chance=('chance','first'),
                   pos_expected=('pos','first'),neg_expected=('neg','first')).reset_index()
        for method,b in v.groupby('mode'):
            t=r.merge(b,on='graph_id',validate='one_to_one')
            assert len(r)==len(t)
            weights=t.decisions/t.decisions.sum()
            target=t.predicted if method=='rotation'else t.chance
            diff=t.credit-target
            error=diff@weights
            se=np.sqrt(np.sum(weights**2*t.variance/t.draws))
            ref=dict(positive=t.pos_expected@weights,negative=t.neg_expected@weights)if method=='rotation'else{}
            rows.append(dict(study=tag,mode=method,graphs=len(r),draws=t.draws.sum(),expected=target@weights,
                  observed=t.credit@weights,error=error,simulation_se=se,standardized=error/se,
                  largest_individual_error=np.max(np.abs(diff)),observed_pos=t.pos@weights,observed_neg=t.neg@weights,**ref))
    output=pd.DataFrame(rows)
    tab(561,'replay',output)
    # S557 used a single permutation per observed BCIAUT block. Quantify
    # spread relative to fixed graph expectations, with source-aware keys.
    a=pd.read_csv(BASE/'s557out/changes555.csv.gz').query("design=='random_per_rotation'")
    q=a.merge(data,on=['study','file','block'],validate='one_to_one')
    assert len(q)==len(a)==4900
    residual=q.rate_x-q.rate_y
    tab(561,'earlier',[dict(arm='BCIAUT one permutation per block',n=len(q),observed=q.rate_x.mean(),
                exact=q.rate_y.mean(),error=residual.mean(),empirical_se=residual.sem(),z=residual.mean()/residual.sem())])
    print('independent draws',v.draws.sum())
    print(output[['study','mode','expected','observed','error','simulation_se','standardized']].round(7).to_string(index=False))


if __name__=='__main__':run()
