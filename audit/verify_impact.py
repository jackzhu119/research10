"""Independent grouped midranks versus half-credit tables for S658/659/661.
All calculations from cached independently sealed inputs. No re-training.
"""
import numpy as np
from first_order import BASE,tab
from yagan_value import arrays
from yagan_signal import verify


def ranks(person,group,y,values,n):
    # Grouped Mann-Whitney score using stable sorts and equal-score blocks.
    # 'person' indexes characters within one subject, not independent people.
    a=person*(group.max()+1)+group
    c=np.bincount(a,weights=y).astype(int)
    d=np.bincount(a)-c
    unit=np.arange(len(c))//(group.max()+1)
    r=[np.bincount(unit,weights=2*c*d,minlength=n)]
    for col in values:
        o=np.lexsort((col,a));s=a[o];v=col[o]
        starts=np.r_[0,np.flatnonzero(np.diff(s)!=0)+1]
        blocks=np.r_[0,np.flatnonzero((s[:-1]!=s[1:])|(v[1:]!=v[:-1]))+1,len(s)]
        mid=np.repeat(blocks[:-1]+blocks[1:]+1,np.diff(blocks))-2*np.repeat(starts,np.diff(np.r_[starts,len(s)]))
        twice=np.bincount(s,weights=mid*y[o])-c*(c+1)
        assert np.all((twice>=0)&(twice<=2*c*d))
        r.append(np.bincount(unit,weights=twice,minlength=n))
    return np.array(r,dtype=np.int64).T


def check(y,f,scores,old,mask=None):
    if mask is None:mask=np.ones_like(y,bool)
    rows,t=np.where(mask)
    v=f[mask]
    full=ranks(rows,v,y[mask],scores,len(y))
    within=ranks(rows,15*v+t//13,y[mask],scores,len(y))
    np.testing.assert_array_equal(old[:,:2],np.stack([full,within],axis=1))
    return np.array([full[:,0].sum()//2,within[:,0].sum()//2,len(scores),old[:,:2].size])


def apply(a,b):
    x=a.copy()
    x[b>0]=np.inf;x[b<0]=-np.inf
    return x


def load(folder,i):
    with np.load(BASE/folder/f'p{i:02d}.npz')as z:return dict(z)


def verify_count(y,ids,fold):
    scores=np.full(len(y),2/13)
    u=y[ids].reshape(-1,13)
    a=ids.reshape(-1,13)
    c=fold[a]
    for j in range(5):
        held=c==j
        available=np.where(held,0,u)
        rem=2-available.sum(1)
        p=np.divide(rem,held.sum(1),out=np.zeros(len(held)),where=held.any(1))
        scores[a[held]]=np.broadcast_to(p[:,None],a.shape)[held]
    hard=np.where(scores==1,1,np.where(scores==0,-1,0))
    return scores,hard


def patient(i):
    reg=arrays(i,'assessment')
    x=arrays(i,'hidden')
    ix=reg['index']
    y=reg['y'][ix]
    f=x['fold'][ix]
    t=load('s658out',i)
    raw=x['raw'][ix]
    scores={'eeg':raw,'protected':np.full(y.shape,.5),'character':np.full(y.shape,.5)}
    for name in ['observed','shared','independent','known']:
        pr,h=verify_count(reg['y'],ix if name=='known'else x[name],x['fold'])
        np.testing.assert_array_equal(h[ix],t[name+'_force'])
        np.testing.assert_array_equal(pr[ix],t[name+'_q'])
        scores[name]=pr[ix]
        scores[name+'joint']=apply(raw,h[ix])
    scores['forced']=t['observed_force']
    # The full-character quota is not constant after event splitting.
    # Rebuild it from the training labels within each recovered character.
    z=np.full_like(x['raw'],30/195)
    for ids in x['observed']:
        for j in range(5):
            test=x['fold'][ids]==j
            if test.any():z[ids[test]]=(30-reg['y'][ids[~test]].sum())/test.sum()
    scores['character']=z[ix]
    a=check(y,f,[scores[k].ravel()for k in t['keys']],t['counts'])
    fit=load('s659match/fitted',i)
    old=load('s659match/readout',i)
    use=fit['use']
    p=fit['protected'];e=fit['exposed'];h=fit['hard']
    scores=dict(exposed=e,protected=p,augmented=apply(p,t['observed_force'][use]),
                same_labels=apply(e,h),matched_add=apply(p,h))
    b=check(y[use],f[use],[scores[k].ravel()for k in old['keys']],old['counts'])
    scores=dict(event=fit['event'],run=raw)
    b+=check(y,f,[scores[k].ravel()for k in old['all_keys']],old['all_counts'])
    v=load('s661plan',i)
    path=BASE/'s661fits'/f'p{i:02d}'
    saved=load('s661score',i)['counts']
    mask,bank=v['mask'],v['bank']
    di=bank,np.arange(len(bank))
    off=1-bank,di[1]
    h=v['hard'][di]
    # Rebuild forces using the exact labels visible to each bank.
    for j in range(2):
        visible=np.full(len(reg['y']),-1)
        visible[ix.ravel()[v['train'][j]]]=v['labels']
        assert (visible[ix.ravel()[v['test']]]==-1).all()
        u=x['observed'].reshape(-1,13)
        truth=visible[u]
        zero=(truth==1).sum(1)==2
        one=(truth==0).sum(1)==11
        r=np.zeros_like(visible)
        r[u[zero]]=-1;r[u[one]]=1
        np.testing.assert_array_equal(r[ix.ravel()[v['test']]],v['hard'][j])
    c=np.zeros(4,dtype=int)
    for q,s in enumerate([47201,47202,47203,0]):
        if s:
            z=[]
            for j in range(2):
                with np.load(path/f'bank{j}_{s}.npz')as f0:z.append(f0['score'].astype(float))
            pred=np.stack(z)
        else:
            with np.load(path/'oas.npz')as r:pred=r['score']
        observed=pred[di];hidden=pred[off]
        c+=check(y[v['use']],f[v['use']],[hidden,observed,apply(observed,h),h],saved[q],mask)
    return np.array([a,b,c])


def main():
    for k in ['assessment','hidden']:verify(k)
    x=np.sum([patient(i)for i in range(2,19)],axis=0)
    tab(661,'midranks',[dict(stage=m,people=17,pair_checks=r[0],cycle_pair_checks=r[1],
            checked_score_vectors=r[2],integer_entries=r[3],differences=0)
            for m,r in zip([658,659,661],x)])


if __name__=='__main__':main()
