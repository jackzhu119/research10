"""S318. Physical layout and feature extraction from four UCI speech collections."""
import io,subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd
from uci_source import release,ROOT,BASE

def frames(txt,p):
    blocks=[];x=[]
    for line in txt.splitlines()+[b'']:
        if line.strip():
            u=line.split()
            if len(u)!=p:raise ValueError(('feature dimension',len(u),p))
            x.append(u)
        elif x:blocks.append(np.array(x,float));x=[]
    lengths=np.array([len(a)for a in blocks])
    return np.stack([a.mean(0)for a in blocks]),lengths

def groups(a,labels,n):
    assert len(a)==len(labels)and set(np.unique(labels))==set(range(n))
    return [a[np.flatnonzero(labels==i)]for i in range(n)]

def load(i):
    out=[];meta=[]
    with release(i)as z:
        if i==152:
            v=np.loadtxt(io.BytesIO(z.read('vowel-context.data')))
            assert v.shape==(990,14)
            for j in range(15):
                u=v[v[:,1]==j]
                assert len(u)==66 and len(set(u[:,0]))==1
                a=groups(u[:,3:13],u[:,-1],11)
                assert all(len(f)==6 for f in a)
                out.append(a)
                meta.append(dict(stage='train' if u[0,0]==0 else 'test',entries=len(u),conditions=11,
                       minimum=6,maximum=6,features=10))
            assert sum(d['stage']=='train'for d in meta)==8
        elif i==54:
            for h,file in enumerate(['isolet1+2+3+4.data.Z','isolet5.data.Z']):
                v=subprocess.run(['gzip','-dc'],input=z.read(file),capture_output=True,check=True).stdout
                a=np.loadtxt(io.BytesIO(v),delimiter=',')
                assert a.shape==[(6238,618),(1559,618)][h]
                t=groups(a[:,:-1],a[:,-1]-1,26)
                out.append(t)
                meta.append(dict(stage=['train','test'][h],entries=len(a),conditions=26,
                  minimum=min(map(len,t)),maximum=max(map(len,t)),features=617,
                  descending=int(np.sum(np.diff(a[:,-1])<0))))
        elif i in (128,195):
            for stage in ['train','test']:
                if i==128:
                    x,L=frames(z.read('ae.'+stage),12)
                    ns=[int(t)for t in z.read('size_ae.'+stage).split()]
                    assert len(ns)==9 and sum(ns)==len(x)
                else:
                    x,L=frames(z.read(stage.title()+'_Arabic_Digit.txt'),13)
                    ns=[660 if stage=='train'else 220]*10
                    assert sum(ns)==len(x)
                t=np.split(x,np.cumsum(ns)[:-1])
                out.append(t)
                meta.append(dict(stage=stage,entries=len(x),conditions=len(t),
                    minimum=min(ns),maximum=max(ns),features=x.shape[1],min_frames=int(L.min()),max_frames=int(L.max())))
        else:raise ValueError(i)
    for group in out:
        for a in group:
            if not np.isfinite(a).all():raise ValueError('nonfinite')
    return out,meta

def cycle_means(v,width):
    return np.stack([v[j:j+width].mean(0)for j in range(0,len(v),width)])
def paired_sets(i,d):
    """Return tuples (speaker or archive, pair, X,Y, reference1, reference2)."""
    if i==152:
        for j,t in enumerate(d):
            v=np.stack(t)
            for r in range(3):
                keep=np.delete(np.arange(6),[r,r+3])
                yield j,r,v[:,r],v[:,r+3],v[:,keep[::2]].mean(1),v[:,keep[1::2]].mean(1)
    elif i==128:
        v=np.stack(d[0])
        a,b=[np.stack([q[t::2].mean(0) for q in d[1]])for t in (0,1)]
        for r in range(15):yield 0,r,v[:,r],v[:,r+15],a,b
    elif i==54:
        x=[cycle_means(a,2)for a in d[0]]
        # All train label counts are even. The final singleton in the test data
        # is kept with its observed weight in the appropriate reference group.
        assert all(len(a)%2==0 for a in d[0])
        ref=[np.stack([a[((np.arange(len(a))//2)%2)==h].mean(0)for a in d[1]])for h in (0,1)]
        for j in range(min(map(len,x))//2):
            u,v=[np.stack([f[2*j+h]for f in x])for h in (0,1)]
            yield 0,j,u,v,*ref
    elif i==195:
        # Ten-utterance groups are ordered chunks, not asserted speakers.
        v=np.stack([cycle_means(a,10)for a in d[0]]).reshape(10,2,33,13)
        z=np.stack([cycle_means(a,10)for a in d[1]]).reshape(10,2,11,13)
        # Alternation across the full ordered list makes 11 groups per reference
        # and balances 5/6 vs 6/5 across the two original strata.
        ref=[z.reshape(10,22,13)[:,h::2].mean(1)for h in (0,1)]
        for s in range(2):
            for h in range(16):yield 0,16*s+h,v[:,s,2*h],v[:,s,2*h+1],*ref
    else:raise ValueError(i)
def run():
    dst=BASE/'s318voice';dst.mkdir(exist_ok=True)
    out=[];counts=[]
    for i in (152,128,54,195):
        d,m=load(i)
        out.extend(dict(id=i,**z)for z in m)
        np.savez_compressed(dst/f'original-{i}.npz',**{f'b{h:02}c{k:02}':u for h,t in enumerate(d)for k,u in enumerate(t)})
        q=list(paired_sets(i,d))
        v=np.stack([a[2:]for a in q])
        assert len(set((a[0],a[1])for a in q))==len(q)
        np.savez_compressed(dst/f'panel-{i}.npz',index=np.array([a[:2]for a in q]),data=v)
        train=sum(z['entries']for z in m if z['stage']=='train')
        test=sum(z['entries']for z in m if z['stage']=='test')
        unused={54:train-4*len(q)*26,195:train-20*len(q)*10,128:0,152:0}[i]
        counts.append(dict(id=i,train=train,test=test,conditions=v.shape[2],features=v.shape[3],
            blocks=len(q),per_person=int(i==152),unused_train=unused,nonfinite=int((~np.isfinite(v)).sum())))
    pd.DataFrame(out).to_csv(dst/'source.csv',index=False)
    dest=ROOT/'results/S318';dest.mkdir(exist_ok=True)
    a=pd.DataFrame(counts)
    a.to_csv(dest/'inputs.csv',index=False)
    print(a.to_string(index=False))
if __name__=='__main__':run()

