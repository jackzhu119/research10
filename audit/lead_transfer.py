"""S719. Re-use a single selected derivation across visits or displays.
No destination labelled trials for frozen transfer. For refit the choice is
unchanged, only the two already-selected measured signals would be needed.
Full menus of pairs serve the audit and are not needed at deployment.
"""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np,pandas as pd
from lead_choice import (fr,BASE,ROOT,PLAN,VOTE,CHOICE,ASSESS,PANELS,GIP,ROSTER,
           SCHEMES,save,path,tab,digest,check,locked,auc,head,moments,margin)
from forward_command import exact_choice
from lead_outcome import task
from lead_identity import METHOD,measure,adjust
from forward_design import WAVE

PAIRED=('Lee','GIPSA')
MODES=('reuse','refit')
NATIVE=BASE/'s719cross'
OUT=BASE/'s719result'


def pairs(g):
    if g=='Lee':return [[(('Lee',i,1),('Lee',i,2))for i in ROSTER['Lee']]]
    if g=='GIPSA':
        return [[((a,i,1),(b,i,1))for i in range(2,22)]for a,b in [('pc','vr'),('vr','pc')]]
    raise ValueError()


def direct(job):
    g,i,v=job
    if g=='Lee':
        out=[]
        for stage in ['train','test']:
            with np.load(WAVE/'wave'/f'open-{i:02d}-{v}-{stage}.npz')as z:
                # Only these two separate channel means are differenced below.
                out.append((z['sums'][:,4:16,:]*(z['scale']/50.)).transpose(0,2,1))
        return out
    r=fr.record(fr.NATIVE,g,i)
    return [r['x'][r['block']<6],r['x'][r['block']>=6]]


def extract(x,j,k):
    z=x[:,j,:]-x[:,k,:]
    if z.shape[1]>12:
        cuts=(np.arange(13)*128+19)//20
        z=np.stack([z[:,a:b].mean(1)for a,b in zip(cuts,cuts[1:])],1)
    return z-z.mean(1,keepdims=True)


def read(job):
    state,_,ps=locked(job)
    with np.load(path(job,PLAN))as a:sites=tuple(a['sites'])
    with np.load(path(job,ASSESS))as a:
        np.testing.assert_array_equal(a['pairs'],ps)
        coeff=a['weights']
    return state,ps,sites,coeff


def one(jobs):
    source,dest=jobs
    src,pairs0,sites0,weights=read(source)
    other,pairs1,sites1,fit=read(dest)
    assert sites0==sites1
    np.testing.assert_array_equal(pairs0,pairs1)
    n,k,R,x,y,r,b,t=other
    assert source[1]==dest[1]and source!=dest
    a,truth,aliases=task(dest,n,k,R,t)
    source_raw=direct(source)[0];dest_raw,query=direct(dest)
    area=[];decisions=[];max_score=0.;max_wave=0.;mis=0;ties=0
    for j,(p,q)in enumerate(pairs0):
        # In the first arm source coefficients are used unchanged. Neither
        # destination calibration nor any target label enters that fit.
        trial=b[:,p]-b[:,q]
        trial2=extract(query,p,q)
        max_wave=max(max_wave,np.max(abs(trial-trial2)))
        np.testing.assert_allclose(trial,trial2,atol=2.e-9,rtol=1.e-8)
        scores=[];aucs=[]
        for index,(stored,cal,labels)in enumerate(((weights[j],source_raw,src[4]),(fit[j],dest_raw,y))):
            new=head(moments(extract(cal,p,q),labels))
            raw=margin((stored[:-1],stored[-1]),trial)
            alternative=margin(new,trial2)
            max_score=max(max_score,float(np.max(abs(raw-alternative))))
            np.testing.assert_allclose(raw,alternative,atol=1.e-7,rtol=1.e-8)
            credit,delta,tie=exact_choice(a,raw,truth,n,k)
            rechecked,_,_=exact_choice(a,alternative,truth,n,k)
            np.testing.assert_array_equal(credit,rechecked)
            mis+=delta;ties+=tie
            aucs.append(auc(t,raw));scores.append(credit)
        area.append(aucs);decisions.append(scores)
    area=np.array(area).T;decisions=np.stack(decisions,axis=1)
    with np.load(path(dest,ASSESS))as a:
        np.testing.assert_array_equal(decisions[1],a['correct'])
        np.testing.assert_array_equal(area[1],a['auc'])
    with np.load(path(source,CHOICE))as a:policy=a['policy'][0]
    with np.load(path(dest,CHOICE))as a:fresh=a['policy'][0]
    save(path(dest,NATIVE),auc=area,correct=decisions,policy=policy,fresh=fresh,source=source,
         input_sites=sites0,pairs=pairs0,modes=MODES)
    return dict(source=source[0],destination=dest[0],people=1,commands=len(truth),
          decisions=len(truth)*len(pairs0)*2,flashes=len(t),layouts=len(pairs0),
          max_score=max_score,max_wave=max_wave,ranking_disagreements=mis,ties=ties)


def stage():
    for f in [PLAN,ASSESS,CHOICE]:check(f)
    jobs=[z for g in PAIRED for t in pairs(g)for z in t]
    assert len(jobs)==92
    with ProcessPoolExecutor(4)as pool:d=pd.DataFrame(pool.map(one,jobs))
    idx=['source','destination']
    agg={k:('max'if k.startswith('max')else'sum')for k in d if k not in idx}
    t=d.groupby(idx).agg(agg).reset_index()
    tab(719,'checks',t)
    tab(719,'cross_seal',[digest([path(z[1],NATIVE)for z in jobs])])
    print(t.to_string(index=False))


def load(z):
    with np.load(path(z[1],NATIVE))as a:
        assert tuple(a['source'])==tuple(map(str,z[0]))
        return a['policy'],a['fresh'],a['correct'][:,:,:,-1].mean(2),a['auc']


def bootstrap(a):
    n=len(a)
    g=np.random.default_rng(719)
    x=g.multinomial(n,np.ones(n)/n,20000)/n
    return float(np.mean(a)),*np.quantile(x@a,[.025,.975])


def result():
    jobs=[z for g in PAIRED for t in pairs(g)for z in t]
    assert digest([path(z[1],NATIVE)for z in jobs])==pd.read_csv(ROOT/'results/S719/cross_seal.csv').iloc[0].to_dict()
    primary=[];extra=[];flow=[];comparison=[]
    for g in PAIRED:
        banks=[[load(z)for z in t]for t in pairs(g)]
        choice,current,credit,aucs=[np.stack([[r[i]for r in visit]for visit in banks])for i in range(4)]
        for method in METHOD:
            k=SCHEMES.index(method)
            w=choice[:,:,k];fresh=current[:,:,k]
            source=(w[:,:,None,:]*credit).sum(-1)
            same=(fresh*credit[:,:,1]).sum(-1)
            for r,mode in enumerate(MODES):
                p=measure(g,method,[(w,credit[:,:,r],aucs[:,:,r])],719,
                          OUT/f'{g}-{method}-{mode}.npz',regime=mode)
                p.update(fresh=same.mean(),choice_concordance=np.minimum(w,fresh).sum(-1).mean())
                if method=='command':primary.append(p)
                else:extra.append(p)
                for j,t in enumerate(pairs(g)):
                    flow.append(dict(panel=g,method=method,regime=mode,source=t[0][0][0],
                        destination=t[0][1][0],people=len(t),own=source[j,:,r].mean(),
                        shuffle=(credit[j,:,r]@w[j].T).mean(),fresh=same[j].mean()))
            for label,z in [('refit_minus_reuse',source[:,:,1]-source[:,:,0]),
                            ('reselect_minus_refit',same-source[:,:,1]),('fresh_minus_reuse',same-source[:,:,0])]:
                avg,lo,hi=bootstrap(z.mean(0))
                comparison.append(dict(dataset=g,method=method,contrast=label,mean=avg,lo=lo,hi=hi))
    adjust(primary)
    tab(719,'transfer',primary);tab(719,'matched',extra)
    tab(719,'directions',flow);tab(719,'cost',comparison)
    tab(719,'seal',[digest(list(OUT.glob('*.npz')))])
    print(pd.DataFrame(primary)[['dataset','regime','own','shuffle','mode','oracle','fresh','advantage','lo','hi','holm']].to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='build':stage()
    elif sys.argv[1]=='read':result()
    else:raise ValueError()
