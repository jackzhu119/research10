"""S484. Fixed graph and event models on full-file, variable-size evaluation units."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from speller_download import streams,FOLDER,NEW,FS
from whole_run_views import DEST
from first_order import BASE,tab
from marker_inference import folds_by_subject,direction,sufficient,adjust
from composition_scores import sign_test
from bin_control import fixed_map
from appliance_eeg import idx,interval
from sparse_lags import features,lags,expected
from rotation_decomposition import save

OUT=BASE/'s484out'


def truth(g,name,ix):
    z=pd.read_csv(FOLDER/g/(name+'_events.tsv'),sep='\t')
    if g=='nm001791':
        c=z.value.to_numpy()
        a=c[c!=898]
        t=np.flatnonzero(a==32779)
        assert np.isin(a[t-1],np.arange(33025,33037)).all()
        assert np.isin(a[t-2],(33285,33286)).all()
        assert len(t)==np.isin(a,(33285,33286)).sum()
        outcome=a[t-2]==33285
        assert np.array_equal(outcome,a[np.isin(a,(33285,33286))]==33285)
    else:
        outcome=(z.trial_type=='Target').to_numpy()
    assert outcome[ix].any() and not outcome[ix].all()
    return outcome[ix]


def bags(g):
    counts={};h=int(fixed_map(FS[g])[1][-1])
    for file in streams(g):
        who=int(file.split('/')[0][4:])
        with np.load(DEST/g/(file+'.npz'))as a:
            names=tuple(a['sites'])
            features0=a['post']
            ix=a['ix'];T=a['ticks']
            banks={k:a[k]for k in ('recorded','permuted','gaussian')}
        n=len(ix)
        G={k:features(v,n,h).astype(float)for k,v in banks.items()}
        Q={k:lags(v,n,h).astype(float)for k,v in banks.items()}
        ref=lags(expected(T,h),n,h)
        y=truth(g,file,ix)
        assert len(y)==n
        counts.setdefault(names,[]).append(dict(who=who,source=file,H=G,
                    time=Q,reference=ref,Y=y,post=features0))
    assert len(counts)==(4 if g==NEW[0]else 1),list(counts)
    return counts


def auc(score,y):
    score=np.asarray(score,dtype=float);y=np.asarray(y)
    if (score.ndim!=1 or score.shape!=y.shape or y.dtype.kind!='b'
         or not np.isfinite(score).all()or not y.any()or y.all()):raise ValueError('two classes')
    a=score[y];b=np.sort(score[~y])
    lo=np.searchsorted(b,a-1.e-10,'left')
    hi=np.searchsorted(b,a+1.e-10,'right')
    return (.5*(lo+hi)).mean()/len(b)


def likelihood(b,Z,Y,starts,n,m):
    raw=Z@b
    peak=np.maximum.reduceat(raw,starts)
    exp=np.exp(raw-np.repeat(peak,n))
    denom=np.add.reduceat(exp,starts)
    p=exp*np.repeat(m/denom,n)
    cost=m@(np.log(denom)+peak)-Y@raw+.5*b@b
    grad=Z.T@(p-Y)+b
    return cost,grad


def train(xs,ys):
    if len(xs)!=len(ys)or not len(ys):raise ValueError('files')
    n=np.array([len(y)for y in ys])
    m=np.array([y.sum()for y in ys],float)
    if not np.all((m>0)&(m<n)):raise ValueError('per-file outcomes')
    # S434 centers each roster before estimating the RMS of each
    # covariate. Here the matched sets are recordings of unequal length.
    X=np.vstack([u-u.mean(axis=0,keepdims=True) for u in xs])
    Y=np.concatenate(ys).astype(float)
    rms=np.sqrt((X*X).mean(0))
    rms[rms==0]=1
    X/=rms
    starts=np.r_[0,np.cumsum(n)[:-1]]
    def fun(b):return likelihood(b,X,Y,starts,n,m)
    r=minimize(fun,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',
               options=dict(maxiter=500,ftol=1.e-13,gtol=1.e-7))
    grad=float(np.max(abs(r.jac))/m.sum())
    if not np.isfinite(r.x).all()or not np.isfinite(grad)or grad>1.e-6:
        raise ArithmeticError((r.message,grad))
    return r.x/rms,grad


def infer(data):
    who=np.array([a['who']for a in data])
    fold=folds_by_subject(who)
    caches=[]
    for i in range(5):
        cases=[a for a,flag in zip(data,fold)if flag==i]
        caches.append(sufficient(np.vstack([v['post']for v in cases]),
                                 np.concatenate([v['Y']for v in cases])))
    for h in range(5):
        test=np.flatnonzero(fold==h);tr=np.flatnonzero(fold!=h)
        if set(who[tr])&set(who[test]):raise ValueError('shared subjects')
        def vector(j):
            return direction([x for k,x in enumerate(caches)if k not in (j,h)])
        held=vector(h)
        inner={j:vector(j)for j in range(5)if j!=h}
        r=[data[j]['post']@inner[fold[j]]for j in tr]
        G=[data[j]['H']['recorded']for j in tr]
        y=[data[j]['Y']for j in tr]
        combined=[np.column_stack([e,b])for e,b in zip(r,G)]
        b,grad=train(G,y)
        w,gradjoint=train(combined,y)
        params=dict(fold=h,erp_w=held,graph_w=b,joint_w=w)
        for j in test:
            a=data[j]
            e=a['post']@held
            p=dict(erp=e)
            for key,suffix in [('recorded',''),('permuted','_perm'),('gaussian','_white')]:
                g=a['H'][key]
                p['graph'+suffix]=g@b
                p['joint'+suffix]=w[0]*e+g@w[1:]
                p['outgoing'+suffix]=a['time'][key][:,0]
            p.update(incoming=a['time']['recorded'][:,1],clock=a['reference'][:,0])
            yield j,p,params,max(grad,gradjoint)


def evaluate(g):
    acc=[];checks=[]
    for montage,data in bags(g).items():
        for j,p,par,grad in infer(data):
            a=data[j]
            meta=dict(dataset=g,channels=len(montage),who=a['who'],file=a['source'],n=len(a['Y']))
            y=a['Y']
            record={k:auc(v,y)for k,v in p.items()}
            acc.append(dict(**meta,**record))
            checks.append(dict(**meta,fold=par['fold'],scaled_gradient=grad,
                joint_erp_weight=par['joint_w'][0],flagged=int(y.sum()),
                clock_errors=int(np.sum(p['outgoing']!=p['clock'])),
                white_logits=int(np.sum(p['joint']!=p['joint_white'])),
                changed_vs_erp=int(abs(record['joint_perm']-record['erp'])>1.e-10)))
            save(OUT/g/(a['source']+'.npz'),**par,**p,Y=y)
    r=pd.DataFrame(acc)
    assert sorted(r.file)==streams(g)
    r.to_csv(OUT/(g+'_auc.csv.gz'),index=False)
    pd.DataFrame(checks).to_csv(OUT/(g+'_fit.csv.gz'),index=False)
    print(g,'done',len(r),r.n.sum(),flush=True)


def report():
    allrows=[];detail=[];results=[];diag=[];descriptive=[]
    for g in NEW:
        r=pd.read_csv(OUT/(g+'_auc.csv.gz'))
        t=pd.read_csv(OUT/(g+'_fit.csv.gz'))
        assert r.file.is_unique and t.file.is_unique
        diag.append(dict(dataset=g,files=len(r),people=r.who.nunique(),
                  flags=t.flagged.sum(),clock_errors=t.clock_errors.sum(),
                  white_logit_errors=t.white_logits.sum(),perm_vs_erp_files=t.changed_vs_erp.sum(),
                  worst_normalized_gradient=t.scaled_gradient.max(),minimum_erp_weight=t.joint_erp_weight.min()))
        k=list(r.columns[5:])
        assert set(['erp','joint','outgoing','joint_perm']).issubset(k)
        for name,d in [('all',r),*r.groupby('channels')]:
            if name!='all'and g!=NEW[0]:continue
            b=d.groupby('who')[k].mean()
            I=idx(g,[0]*len(b),seed=484)
            m=dict(dataset=g,montage=name,people=len(b),runs=len(d),events=d.n.sum())
            dest=allrows if name=='all'else detail
            for key in k:dest.append(dict(**m,key=key,**interval(b[key].to_numpy(),I)))
            for l,r0 in [('outgoing','chance'),('joint','joint_perm'),('joint','erp'),('erp','chance'),
                         ('outgoing','incoming'),('graph','graph_perm')]:
                z=b[l].to_numpy()-(.5 if r0=='chance'else b[r0].to_numpy())
                pos,neg,p=sign_test(z)
                q=dict(**m,left=l,right=r0,pos=pos,neg=neg,p=p,**interval(z,I))
                descriptive.append(q)
                if name=='all'and (l,r0)in [('outgoing','chance'),('joint','joint_perm')]:
                    results.append(q.copy())
    assert len(results)==6
    for q,p in zip(results,adjust([t['p']for t in results])):q['holm']=p
    tab(484,'scores',allrows);tab(484,'montages',detail);tab(484,'checks',diag)
    tab(484,'primary',results);tab(484,'contrasts',descriptive)
    print(pd.DataFrame(allrows).pivot(index='dataset',columns='key',values='estimate').round(6).to_string())
    print(pd.DataFrame(results)[['dataset','left','right','estimate','ci025','ci975','holm']].to_string(index=False))


if __name__=='__main__':
    for g in sys.argv[1:]:
        if g=='summary':report()
        else:evaluate(g)
