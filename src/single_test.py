"""S288b. Keep answers separate from the projection and blind fits."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from single_response import data,prior,signal
from single_display import design,CORE,VIS,view,marks,ROOT,SITES
from response_pairs import METHODS
from speller_decode import train
from stats_common import describe,holm

def ground(base,k):
    out={}
    for scope,f,d in view(base,k):
        p=f.split('/')[0]
        _,v=marks(d,k)
        out[p]=scope,v
    return out

def target(a,v):
    ids=v[a['rows']]
    np.testing.assert_array_equal(ids%10-1,a['letters'])
    h=ids//10-1
    assert (h==h[:,:1]).all()and len(set(h[:,0]))==len(h)
    return h[:,0]

def trained(base):
    d=base/'s288fits'
    assert all((d/f'{tag}.npz').exists()for tag in ('source','early','speller'))
    held=ground(base,CORE)
    u=[];s=[];e=[];y=[];dictionary=set()
    for key,q in data(base,CORE):
        a=target(q,held[key][1])
        dictionary.add(tuple(a))
        letters=q['letters']
        words,B,M,U=design(letters)
        tr=np.flatnonzero((words==a).all(1)).item()
        y.append(U[:,tr]);u.append(M@signal(q['post']))
        s.append(M@signal(q['post'],nbins=3));e.append(M@signal(q['post'],'ocular'))
    y=np.concatenate(y)
    obj=train(np.vstack(u),y)
    fit=train(np.vstack(s),y)
    ocular=train(np.vstack(e),y)
    axes={};notes=[]
    with np.load(d/'source.npz')as c:
        C=c['covariance']
        for k in METHODS:
            axes[k]=c[k]
            score=float(axes[k]@C@obj.w/np.sqrt(axes[k]@C@axes[k]*(obj.w@C@obj.w)))
            notes.append(dict(model=k,supervised_cosine=score,eigen1=c[k+'_summary'][0],
                      eigen2=c[k+'_summary'][1],pattern_anchor=c[k+'_summary'][2]))
    with np.load(d/'speller.npz')as f:axes['speller']=f['full']
    with np.load(d/'early.npz')as f:axes['early']=f['full']
    axes.update(fixed=prior(),supervised=obj.w,ocular=ocular.w,pre=axes['full'],early_supervised=fit.w)
    return axes,pd.DataFrame(notes),dictionary

def targetscores(letters,U,z):
    """Maximum signed projection, unit Frobenius score per candidate.
    Rescale the whole signal by its norm to make tie tolerances independent
    of the acquisition scale. This has no effect on the maximizer.
    """
    n=len(letters)
    den=np.linalg.norm(z)
    if den>0:z=z/den
    a=U.T@z/np.linalg.norm(U,axis=0)
    # Per block: candidate scores on the same projected stream. No
    # final one-of-each constraint imposed at this last stage.
    block=np.stack([np.bincount(g,weights=v,minlength=5)for g,v in zip(letters,z.reshape(n,40),strict=True)])
    return a,block

def score(s,q,words,truth):
    keep=s>=s.max()-1.e-12
    blocks=(words[keep]==truth[None]).mean(0)
    joint=(words[keep]==truth[None]).all(1).mean()
    h=q>=q.max(1,keepdims=True)-1.e-12
    each=(h/h.sum(1,keepdims=True))[np.arange(len(truth)),truth]
    idx=np.flatnonzero((words==truth).all(1)).item()
    return dict(accuracy=blocks.mean(),joint=joint,separate=each.mean(),score=s[idx],
          rank=1+(s>s[idx]+1.e-12).sum()+.5*((abs(s-s[idx])<=1.e-12).sum()-1),ties=keep.sum(),
          **{f'block{i+1}':x for i,x in enumerate(blocks)})

def evaluate(base,axes,bank):
    held=ground(base,VIS);out=[]
    for key,a in data(base,VIS):
        letters=a['letters']
        W,B,M,U=design(letters)
        post=M@signal(a['post']);pre=M@signal(a['pre'])
        ocular=M@signal(a['post'],'ocular');early=M@signal(a['post'],nbins=3)
        def run(k,v):
            x=early if k.startswith('early')else dict(ocular=ocular,pre=pre).get(k,post)
            return targetscores(letters,U,x@v)
        forecast={k:run(k,v)for k,v in axes.items()}
        scope,v=held[key]
        true=target(a,v)
        nominal=len(v)in (200,210)
        if nominal:assert len(letters)==5
        assert np.all(np.sort(letters,axis=1)==np.repeat(np.arange(5),8))
        for label,(s,z)in forecast.items():
            out.append(dict(person=key,scope=scope,standard=nominal,covered=tuple(true)in bank,
                blocks=len(letters),model=label,**score(s,z,W,true)))
    return pd.DataFrame(out)

def run(base):
    dst=ROOT/'results/S288';d=base/'s288out';d.mkdir(exist_ok=True)
    axes,notes,bank=trained(base)
    notes.to_csv(dst/'calibration.csv',index=False);print(notes.round(4).to_string(index=False))
    t=evaluate(base,axes,bank)
    t.to_csv(d/'outcomes.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    q=t[t.standard]
    assert q.person.nunique()==264 and t.person.nunique()==286
    parts=[]
    for name,v in [('all',q),('unseen',q[~q.covered]),('seen',q[q.covered]),('irregular',t[~t.standard])]:
        m=v.groupby('model')[['accuracy','joint','separate','score','rank','ties']].mean()
        n=v.groupby('model').agg(people=('person','size'),blocks=('blocks','sum'))
        parts.append(m.join(n).assign(part=name))
    a=pd.concat(parts);a.to_csv(dst/'transfer.csv')
    print(a[a.part=='all'].round(5).to_string())
    cols=['block1','block2','block3','block4','block5']
    q.groupby('model')[cols].mean().to_csv(dst/'positions.csv')
    g=q.pivot(index='person',columns='model',values='accuracy')
    tests=[]
    for model,refs in [('full',['flat','fixed','shift','pre']),('speller',['flat','fixed'])]:
        for r in refs:
            tests.append(dict(model=model,contrast=r,**describe(g[model]-(.2 if r=='flat'else g[r]))))
    u=pd.DataFrame(tests)
    for key in ('p','sign_p'):u['holm_'+key]=holm(u[key])
    u.to_csv(dst/'effects.csv',index=False)
    print(u[['model','contrast','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(6).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]))
