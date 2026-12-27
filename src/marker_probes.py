"""Shared replays of the S434 whole-person model, with score-level parity checks."""
import numpy as np
import pandas as pd
from marker_inference import metrics,folds_by_subject,direction,sufficient,event_fit
from marker_substitution import OUT as REFERENCE
from first_order import BASE
from unordered_choices import interactions


def batch_cosine(x):
    """S428 directed lag features, preserving permutation equivariance."""
    x=np.asarray(x,dtype=float)
    n,k,h,c=x.shape
    def norm(y):
        z=(y-y.mean(2,keepdims=True)).reshape(n,k,-1)
        d=np.linalg.norm(z,axis=2,keepdims=True)
        return np.divide(z,d,out=np.zeros_like(z),where=d>0)
    A=np.stack([norm(x[:,:,r:])@norm(x[:,:,:-r]).transpose(0,2,1)for r in range(1,9)],axis=-1)
    def reduce(a):
        b=a[:,~np.eye(k,dtype=bool)].reshape(n,k,k-1,8)
        d=b.max(-1)
        return np.concatenate([b.max(2),b.mean(2),d.max(2,keepdims=True),d.mean(2,keepdims=True)],axis=-1)
    return np.concatenate([reduce(A),reduce(A.transpose(0,2,1,3))],axis=-1)


def validate_batch():
    rng=np.random.default_rng(442)
    for k in [4,6,8,9,12,17]:
        X=rng.normal(size=(5,k,12,8));X[0,0]=0.;X[1,0]=X[1,1]
        U=batch_cosine(X)
        np.testing.assert_allclose(U,np.stack([interactions(x)for x in X]),atol=1e-12)
        np.testing.assert_allclose(np.roll(U,18,axis=-1),batch_cosine(X[:,:,::-1]),atol=1e-12)


def real_cross(g,m,ix):
    # Avoid loading the unused simulation arms to minimize volatile memory.
    u=m.iloc[ix]
    X=np.empty((len(ix),12,36))
    for name,h in u.groupby('source'):
        with np.load(BASE/'s434features'/g/(name+'.npz'))as v:
            j=v['ix'];f=v['cross'][:,0]
        p=np.searchsorted(j,h.index)
        np.testing.assert_array_equal(j[p],h.index)
        X[u.index.get_indexer(h.index)]=f[p]
    return X


class Frozen:
    def __init__(self,g,phase,m,z,ix,verify=True):
        self.ix=ix
        self.who=m.person.to_numpy()[ix]
        self.f=folds_by_subject(self.who)
        self.y=z['labels'][ix]
        p=z['post'][ix]
        self.epochs=p.reshape(len(p),12,12,-1)
        self.cross=real_cross(g,m,ix)
        self.graph=z['links'][ix].astype(float)
        self.s=[]
        self.erp=np.zeros(self.y.shape)
        self.weights=[]
        C=[sufficient(p[self.f==i],self.y[self.f==i])for i in range(5)]
        for h in range(5):
            a=self.f==h
            assert not set(self.who[a])&set(self.who[~a])
            prediction=np.zeros(self.y.shape)
            for i in range(5):
                v=self.f==i
                w=direction([c for j,c in enumerate(C)if j not in (h,i)])
                prediction[v]=p[v]@w
            self.erp[a]=prediction[a]
            self.s.append(prediction)
        self.s=np.array(self.s)
        self.w=self.fit(self.cross)
        self.links=self.fit(self.graph)
        self.scores={'single':self.erp,**self.apply(self.cross,self.w),**self.apply(self.graph,self.links,'graph')}
        if verify:
            u=pd.read_csv(REFERENCE/(g+'-'+phase+'.csv.gz'))
            u=u[u.view=='real']
            names={'cosine':'cosine_real','graph':'graph_real'}
            for name,val in self.scores.items():
                q=u[u.model==names.get(name,name)].set_index('ix').loc[ix]
                np.testing.assert_array_equal(q.person.to_numpy(),self.who)
                for k,v in metrics(val,self.y).items():np.testing.assert_allclose(v,q[k],atol=1e-10)

    def fit(self,C):
        ws=[];wt=[]
        for f in range(5):
            tr=self.f!=f
            Q=np.concatenate([self.s[f,tr,:,None],C[tr]],axis=2)
            ws.append(event_fit(C[tr],self.y[tr]))
            wt.append(event_fit(Q,self.y[tr]))
        return np.stack(ws),np.stack(wt)

    def apply(self,X,weights,tag='cosine'):
        w,u=weights
        h=w[self.f];j=u[self.f]
        return {tag:np.einsum('nkc,nc->nk',X,h),
                'joint_'+tag:self.erp*j[:,:1]+np.einsum('nkc,nc->nk',X,j[:,1:])}


def per_subject(who,v):
    return pd.DataFrame(v).groupby(who).mean()


def single_scores(x,y,h):
    p=x.reshape(len(y),12,-1)
    C=[sufficient(p[h==i],y[h==i])for i in range(5)]
    out=np.zeros(y.shape)
    for i in range(5):
        out[h==i]=p[h==i]@direction([u for j,u in enumerate(C)if i!=j])
    return out
