"""S139. Arrival-order inference, no previous cue access or deferred decisions."""
from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import LogisticRegression

SOURCE=('Cho','Dreyer','Farabbi','Graz2a','Graz2b','OpenBMI','Weibo')
PAIRED=('PhysioNet','ZJU','HUST')
HOLDOUT=PAIRED+('Pan',)
BINS=((1,4),(4,7),(7,11),(11,16))

def features(waves):
    a=np.asarray(waves,dtype=np.float64)
    if a.ndim!=3 or a.shape[1:]!=(3,500) or not np.isfinite(a).all():raise ValueError('Expected N by 3 by 500')
    sides=a[:,[0,2]]
    x=np.stack([sides,sides-a[:,1:2],sides-a.mean(axis=1,keepdims=True)],1)
    x=x.reshape(len(a),3,2,5,100)
    hz=abs(np.fft.rfft((x-x.mean(-1,keepdims=True))*np.hanning(101)[:-1],axis=-1))**2
    p=np.stack([hz[...,i:j].sum(-1) for i,j in BINS],-1)
    good=np.isfinite(p).all(2)&(p>0).all(2)
    out=np.zeros_like(good,float)
    out[good]=np.log(p[:,:,1][good])-np.log(p[:,:,0][good])
    return out.reshape(len(a),-1),np.count_nonzero(~good,axis=(1,2,3))

@dataclass
class Margin:
    scale:np.ndarray
    beta:np.ndarray
    def predict(self,X):return (np.asarray(X)/self.scale)@self.beta

def sources(test):
    omit={'Graz2a','Graz2b'} if test.startswith('Graz') else {test}
    return tuple(k for k in SOURCE if k not in omit)

def regression(x,y,w):
    w=np.asarray(w,float);w=w*len(w)/w.sum()
    scale=np.sqrt(w@(x*x)/len(w));scale[scale==0]=1.
    model=LogisticRegression(fit_intercept=False,C=1.,solver='lbfgs',max_iter=1000,tol=1.e-9)
    model.fit(x/scale,y,sample_weight=w)
    if model.n_iter_[0]>=model.max_iter:raise ArithmeticError('Training failed to converge')
    return Margin(scale,model.coef_[0])

def fit(data,studies):
    raw=[];label=[];weight=[]
    for ds in studies:
        n=len(data[ds])
        for p,(x,y) in data[ds].items():
            raw.append(x);label.append(y);weight.append(np.full(len(x),1./(n*len(x))))
    x,y,w=map(np.concatenate,(raw,label,weight))
    model=regression(x,y,w)
    flip=regression(x,1-y,w)
    err=np.max(abs(model.beta+flip.beta))
    if err>1.e-6:raise ArithmeticError('Reversal failure')
    return model,len(y),err

class Pair:
    """The caller restarts the phase at actual run boundaries."""
    def __init__(self):self.previous=None
    def read(self,z):
        if self.previous is None:
            self.previous=z
            return z
        score=z-self.previous
        self.previous=None
        return score

def decisions(score):
    """Probability of choosing right, with fair coin ties."""
    return .5+.5*np.sign(score)

def performance(y,p):
    """Percent accuracy and balanced accuracy; no threshold fitted."""
    y=np.asarray(y);p=np.asarray(p)
    if p.shape!=y.shape or not (np.isfinite(p).all() and np.all((p>=0)&(p<=1)) and set(y)<={0,1}):raise ValueError
    good=np.where(y==1,p,1-p)
    return dict(accuracy=100*good.mean(),ba=50*sum(good[y==a].mean() for a in [0,1]) if len(set(y))==2 else np.nan,
                right_pct=100*p.mean(),correct=good.sum(),events=len(y))

def oracle(s,y):
    """Diagnostic only: average over all other same-class first slots in this run."""
    if len(s)%2 or len(s)!=len(y):raise ValueError
    v=s[1::2,None]-s[None,::2]
    keep=y[::2,None]==y[None,::2]
    np.fill_diagonal(keep,False)
    n=keep.sum(1)
    return np.divide((decisions(v)*keep).sum(1),n,where=n>0,out=np.full(len(n),np.nan))
