"""S732. Use actual stored prompts, with a second, train-only scoring path."""
import collections
import numpy as np
import pandas as pd
from conditional_schedule import schedules,partitions,file,assess,tab,ROOT,digest
from lead_choice import JOBS,ASSESS,check,path
from gain_lock import OTHER


def extra():
    check(ASSESS)
    for g in OTHER:
        phases=sorted(set(j[2]for j in JOBS if j[0]==g))
        for p in phases:
            tasks=sorted([j for j in JOBS if j[0]==g and j[2]==p])
            assert len({j[1]for j in tasks})==len(tasks)
            rows=[]
            for job in tasks:
                with np.load(path(job,ASSESS))as f:rows.append(f['answer'])
            assert len(set(map(len,rows)))==1
            yield dict(panel=g,unit='item',phase=p),np.stack(rows)


def integer_simplex(r,T):
    """Projection at scale T. Active set by pruning; no sort/threshold search."""
    assert int(r.sum())==T>0
    active=np.ones_like(r,dtype=bool)
    while True:
        size=active.sum()
        assert size>0
        z=size*r-(r[active].sum()-T)
        if np.all(z[active]>0):
            assert (z[~active]<=0).all()
            z[~active]=0
            assert int(z.sum())==size*T
            return z,int(size*T)
        active&=z>0


def blind(train,slope=None):
    """No held labels, held vocabulary or held inventories in this call."""
    names,index=np.unique(train,return_inverse=True)
    m,L=train.shape
    labels=index.reshape(train.shape)
    d=np.bincount(labels.ravel())
    T=m*L
    rows=[]
    for col in labels.T:
        c=np.bincount(col,minlength=len(names))
        probs={'prior':(d,T),'peer':(L*c,T),'reflected':integer_simplex(2*d-L*c,T)}
        if slope is not None:
            # Exact rational public comparison from an independently
            # computed numerator and denominator.
            a,b=slope
            w=d*b-a*m*(L*c-d)
            probs['public']=integer_simplex(w,b*T)
        rows.append(probs)
    return {j:k for k,j in enumerate(names)},rows


def scale(x,f):
    L=x.shape[1]
    def v(d):
        return sum((c%L)*(L-c%L)for c in collections.Counter(d.ravel()).values())
    g=v(x);h=sum(v(x[f==j])for j in set(f))
    if h==g:return 0,1
    return h-g,max(collections.Counter(f).values())*((len(set(f))-2)*g+h)


def verify(x,f,q,slope=None):
    vals=collections.defaultdict(float)
    missing=0
    for j in set(f):
        vocab,rows=blind(x[f!=j],slope)
        for col,layer in zip(x[f==j].T,rows):
            c=collections.Counter(col)
            missing+=sum(v for u,v in c.items()if u not in vocab)
            for name,(v,T)in layer.items():
                hit=v==v.max()
                loss=len(col)*(1+sum((int(z)/T)**2 for z in v))
                credit=0
                for u,k in c.items():
                    if u in vocab:
                        idx=vocab[u]
                        loss-=2*k*(int(v[idx])/T)
                        if hit[idx]:credit+=k
                vals[name+'_brier']+=loss/x.size
                vals[name+'_credit']+=credit/(hit.sum()*x.size)
    errors=[abs(q[key]-v)for key,v in vals.items()]
    assert max(errors)<1.e-11,vals
    return dict(unseen=missing,checks=len(errors),discrepancy=max(errors))


def evaluate():
    data=[];checks=[]
    fo=pd.read_csv(ROOT/'results/S731/globally_balanced.csv').to_dict('records')
    for _,meta,x,b in schedules():
        for f in partitions(len(x)):
            e=fo.pop(0)
            assert all(meta[k]==e[k] for k in meta) and e['folds']==len(set(f))
            checks.append(dict(**meta,folds=len(set(f)),**verify(b,f,e,scale(x,f))))
        data.append((meta,x))
    assert not fo
    tab(732,'global_verification',checks)
    data.extend(extra())
    assert len(data)==35
    results=[]
    for meta,x in data:
        for f in partitions(len(x)):
            q=assess(x,f)
            r=verify(x,f,q)
            results.append(dict(**meta,people=len(x),slots=x.shape[1],folds=len(set(f)),
                           cells=x.size,**r,**q))
    tab(732,'actual',results)
    df=pd.DataFrame(results)
    for loo,d in df.groupby(df.people==df.folds):
        print('LOO'if loo else'5-fold','total',len(d))
        for method in ('peer','reflected'):
            g=d[method+'_gain']
            print(method,'positive',sum(g>1.e-10),'negative',sum(g< -1.e-10),'tied',sum(abs(g)<=1.e-10))
        if loo:print(d[d.unit.isin(['item','prefix'])][[
            'panel','phase','prior_credit','peer_credit','reflected_credit','peer_gain','reflected_gain'
        ]].round(5).to_string(index=False))
    print('largest direct discrepancy',df.discrepancy.max())


if __name__=='__main__':evaluate()
