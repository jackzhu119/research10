"""S427. A change of benchmark composition on real recorded repetitions.

Each cell is a command and one physical partition. The procedure does not
change any EEG, create counterfactual labels, or estimate the effect of a
newly assigned human display. Timing matching sees only permuted waveforms.
"""
import sys
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from first_order import BASE,LCD,tab
from marker_masks import VIEWS,fetch
from household_controls import raw
from appliance_eeg import idx,interval,collect,bins,regularized_direction,center
from epoch_reassembly import approximate

OUT=BASE/'s427out'
METHODS=['erp','position','joint','explicit','explicit_joint','reversed','reversed_joint','noise','noise_joint']


def partitions(M):
    """Return the two unordered partitions, or a single one in item designs.
    IDs are deterministic in the space of physical masks. No label argument.
    """
    k=M.shape[1]
    masks,code=np.unique(M,axis=0,return_inverse=True)
    if not len(masks)or masks.sum(1).min()==0:return
    U=masks.astype(int)
    if np.all(U.sum(1)==1)and len(U)==k:
        return [np.arange(k)],code
    if k not in (36,72) or len(U)!={36:12,72:17}[k]:return
    same=U@U[0]!=1
    a,b=np.flatnonzero(same),np.flatnonzero(~same)
    if sorted((len(a),len(b)))!={36:[6,6],72:[8,9]}[k]:return
    if not all(np.all(U[i].sum(0)==1)for i in (a,b)):return
    if not (U[a]@U[b].T==1).all():return
    return [a,b],code


def winner(score,ind):
    t=np.isclose(score,score.max(),rtol=0,atol=1.e-10)
    return t[ind]/t.sum()


def guess(x,rng):
    """A single shuffle, a separate Hungarian path on each input law.
    Return physical indexing after completing the path search.
    """
    p=rng.permutation(len(x))
    z=x[p]
    paths={}
    for name,value in [('position',z),('reversed',z[:,::-1]),('noise',rng.normal(size=z.shape))]:
        _,path=approximate(value,range(1,9))
        paths[name]=None if path is None else p[path]
    paths['explicit']=np.arange(len(x))
    return paths


def evaluate(s,cut,paths,y):
    k=len(s)
    ans=dict(erp=winner(s,y))
    for m,a in paths.items():
        u=np.zeros(k)
        if a is not None:
            first=a[np.isin(a,cut)][0]
            u[cut==first]=1.
        key='joint' if m=='position'else m+'_joint'
        ans[m]=winner(u,y)
        ans[key]=winner(s+np.log(k-1)*u,y)
        ans[m+'_support']=int(a is not None)
        ans[m+'_order']=float(u[0]+(a is None)/k)
        ans[m+'_tail']=float(u[-1]+(a is None)/k)
    return ans


def passes(meta,A,ok,x,score,target,rng,start=0):
    assert len(A)==len(ok)==len(x)==len(score)
    diag=dict(**meta,events=len(A),unsupported=int((~ok).sum()),recognized=0,reps=0,
              complete=0,invalid_order=0,no_eeg=0,remainder=0,cells=0,skip=start)
    cuts=partitions(A)
    results=[]
    if cuts is None:return results,diag
    axes,code=cuts
    width=sum(map(len,axes))
    diag.update(recognized=1,reps=len(A)//width,remainder=len(A)%width,cells=len(axes))
    for j in range(start*width,len(A)-width+1,width):
        sel=slice(j,j+width)
        if len(np.unique(code[sel]))!=width:
            diag['invalid_order']+=1
            continue
        if not ok[sel].all():
            diag['no_eeg']+=1
            continue
        diag['complete']+=1
        paths=guess(x[sel],rng)
        for h,axis in enumerate(axes):
            ix=np.flatnonzero(np.isin(code[sel],axis))
            assert len(ix)==len(axis) and np.all(A[sel][ix].sum(0)==1)
            # Join with the cue only here. A partition has exactly one
            # covering group under every possible cue.
            hit=np.flatnonzero(A[sel][ix,target])
            assert len(hit)==1
            y=int(hit[0])
            outcomes=evaluate(score[sel][ix],ix,paths,y)
            results.append(dict(**meta,k=len(ix),axis=h,rep=j//width,slot=y,**outcomes))
    return results,diag


def episodes(g):
    if g in ('EP','SP'):
        for m,t,A,X,ok in raw(g):
            yield m['tag'],m['person'],0,m['stage'],A,X,ok,m['cue'],m['status'],m['pilot']
    else:
        prev=None
        for m,A,shape in fetch(g):
            if prev!=m['file_hash']:
                prefix=VIEWS/m['folder']/('%03d'%m['index'])
                with np.load(str(prefix)+'-x.npz')as a:x,ok=a['x'].astype(float),a['supported']
                with np.load(str(prefix)+'-s.npz')as a:trial=a['trial']
                prev=m['file_hash']
            sel=trial==m['trial']
            assert sel.sum()==len(A)
            yield g+'_'+m['condition'],m['person'],m['session'],int(m['phase']=='Test'),A.astype(bool),x[sel],ok[sel],m['cue'],m['status'],int(m.get('discovery',0))


def external(g):
    pool=defaultdict(list);tr=defaultdict(list);counts=[]
    for i,(tag,person,session,test,A,X,ok,cue,status,pilot)in enumerate(episodes(g)):
        key=(tag,person,session)
        covered=status=='usable'and 0<=cue<A.shape[1]
        counts.append(dict(tag=tag,person=person,session=session,test=test,command=i,events=len(A),eligible=covered))
        if not covered:continue
        Z=center(X[:,4:].astype(float)).reshape(len(A),-1)
        if test:
            m=dict(tag=tag,person=person,command=i,pilot=pilot)
            pool[key].append((m,A,ok,X,Z,cue))
        else:
            tr[key].append((Z[ok],A[ok,cue]))
    ans=[];diag=[];rng=np.random.default_rng(427)
    for key,items in pool.items():
        train=tr[key]
        if not train:continue
        z,y=(np.concatenate(v) for v in zip(*train))
        w=regularized_direction(z,y)
        for m,A,ok,X,Z,cue in items:
            q,d=passes(m,A,ok,X,Z@w,cue,rng)
            diag.append(d);ans.extend(q)
    return ans,diag,counts


def native(g):
    b=collect(g,['key','phase','frame','flash','digits','cue','person'])
    rng=np.random.default_rng(427)
    k=6 if g=='BS'else 4
    X=bins(b.flash,'post')
    Z=X.reshape(*X.shape[:2],-1)
    actual=Z[(b.phase=='Q')]
    assert np.isfinite(actual).all()
    Y=b.digits==b.cue[:,None]
    e=[5,16,24,25,26,28,30,29]
    ans=[];diag=[];counts=[]
    for p in sorted(set(b.person[b.phase=='Q'])):
        tr=(b.person==p)&(b.phase!='Q')
        if not tr.any():tr=b.phase!='Q'
        if g=='BS' and not tr.any():tr=(b.person!=p)
        assert tr.any()
        w=regularized_direction(Z[tr],Y[tr])
        ix=np.flatnonzero((b.person==p)&(b.phase=='Q'))
        if g!='BS':
            with np.load(BASE/'s378out'/g/('%02d.npz'%p))as a:
                np.testing.assert_array_equal(a['answer'],b.cue[ix])
                np.testing.assert_array_equal(a['ids'],b.digits[ix])
                np.testing.assert_allclose(a['flash'],Z[ix]@w,rtol=1e-7,atol=1.e-8)
        for i in ix:
            A=np.eye(k,dtype=bool)[b.digits[i]]
            m=dict(tag=g,person=p,command=i,pilot=0)
            X0=b.flash[i,:,6:22][:,:,e].astype(float)
            ok=np.ones(len(A),bool)
            q,d=passes(m,A,ok,X0,Z[i]@w,b.cue[i],rng,0 if k==6 else 2)
            diag.append(d);ans.extend(q)
            counts.append(dict(tag=g,person=p,test=1,command=i,events=len(A),eligible=True))
    return ans,diag,counts


def run(g):
    OUT.mkdir(exist_ok=True)
    ans,d,c=(native if g in (*LCD,'BS')else external)(g)
    for name,a in [('scores',ans),('audit',d),('coverage',c)]:
        pd.DataFrame(a).to_csv(OUT/(g+'-'+name+'.csv'),index=False)
    if d:print(g,pd.DataFrame(d).groupby('tag')[['recognized','reps','complete','invalid_order','no_eeg']].sum().to_string(),flush=True)
    print(g,'partition repetitions',len(ans),flush=True)


if __name__=='__main__':
    for g in sys.argv[1:]:run(g)
