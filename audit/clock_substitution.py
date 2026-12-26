"""S429. Replay verified ERP operators on independent Gaussian carriers."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from erp_extract import eeg_view
from first_order import BASE
from real_composition import episodes,partitions
from marker_masks import VIEWS,fetch
from household_controls import raw
from unordered_choices import interactions,encode
from learn_composition import load
from rotation_decomposition import save

HOME=BASE/'s429features'


def timing(g):
    if g in ('EP','SP'):
        for m,t,A,X,ok in raw(g):yield t,int(m['rate']),A
    else:
        prev=None
        for m,A,shape in fetch(g):
            if prev!=m['file_hash']:
                prefix=VIEWS/m['folder']/('%03d'%m['index'])
                with np.load(str(prefix)+'-s.npz')as a:trial=a['trial'];t=a['tick'];rate=int(a['rate'])
                prev=m['file_hash']
            yield t[trial==m['trial']],rate,A


def binned(r,t,rate,verify=False):
    obs=dict(tick=t,rate=rate)
    d=eeg_view(r,obs)
    assert d['supported'].all()
    z=d['x'].astype(float)
    if verify:
        edges=np.ceil(np.arange(-4,13)*rate/20).astype(int)
        alt=np.stack([r[t[:,None]+np.arange(a,b)].mean(1)for a,b in zip(edges,edges[1:])],axis=1)
        alt-=alt[:,:4].mean(1,keepdims=True)
        np.testing.assert_allclose(alt,z,atol=2e-7,rtol=1.e-7)
    return z


def draw(t,rate,rng,independent=False,verify=False):
    # Distinct windows on a fresh stream have the same marginal law.
    ix=t-t[0]+rate
    if independent:ix=rate*(np.arange(len(ix))+1)
    r=rng.standard_normal((int(ix[-1])+rate+1,8))
    return binned(r,ix,rate,verify)


def create(g):
    HOME.mkdir(exist_ok=True)
    d,Z=load(g)
    gen=np.random.default_rng([428,ord(g[0]),len(g)])
    pos=0;output=[];checks=[];mapping=[]
    for i,((tag,person,session,test,M,X,ok,cue,status,pilot),(t,rate,B))in enumerate(zip(episodes(g),timing(g),strict=True)):
        np.testing.assert_array_equal(M,B)
        if status!='usable'or not 0<=cue<M.shape[1]:continue
        shape=partitions(M)
        if shape is None:continue
        axes,code=shape
        if set(map(len,axes))!={6}:continue
        width=sum(map(len,axes))
        for j in range(0,len(M)-width+1,width):
            r=slice(j,j+width)
            if len(np.unique(code[r]))!=width or not ok[r].all():continue
            p=gen.permutation(width)
            x=X[r][p]
            dummy=gen.normal(size=x.shape)
            if not test:
                pos+=len(axes);continue
            rng=np.random.default_rng([429,ord(g[0]),len(g),i,j])
            white=draw(t[r],rate,rng,verify=j==0)[p]
            disjoint=draw(t[r],rate,rng,True,verify=j==0)[p]
            F=encode(x,dummy)
            W=encode(white,disjoint)
            independent=encode(disjoint,white)
            assert np.array_equal(W[:,132:],independent[:,96:132])
            if j==0:
                np.testing.assert_allclose(interactions(white[:,::-1]),
                   np.roll(W[:,96:132],18,axis=1),atol=1.e-12)
            for h,ax in enumerate(axes):
                a=np.flatnonzero(np.isin(code[r][p],ax))
                row=d.iloc[pos]
                assert row.command==i and row.rep==j//width and row.axis==h and row.test
                np.testing.assert_array_equal(Z[pos],F[a].astype('float32'))
                assert row['first']==np.argmin(p[a])and row['last']==np.argmax(p[a])
                ff=np.stack([W[a,:132],independent[a,:132]])
                output.append(ff.astype('float32'));mapping.append(pos)
                checks.append([width,rate,np.diff(t[r]).min(),np.diff(t[r]).max()])
                pos+=1
    assert pos==len(d)
    np.testing.assert_array_equal(np.where(d.test.to_numpy())[0],mapping)
    save(HOME/(g+'.npz'),X=np.stack(output),map=mapping,check=checks)
    print(g,len(output),'test partitions',flush=True)


if __name__=='__main__':
    for g in sys.argv[1:]:create(g)
