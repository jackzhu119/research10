"""Scoring after the answer-free fit. Keep targets outside the training API."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from response_pairs import read,SCALP,STUDIES,anchor,METHODS
from stats_common import describe,holm
from attention_design import ROOT,unpack,tables
from difference_code import design as choices
from speller_decode import train
from scipy.linalg import norm

def labels(base,study,keys,obs,bank):
    """Join targets only for scoring and for the supervised reference."""
    if study.startswith('spell'):
        k=STUDIES[study];book=choices(base)
        rows=json.loads((base/'s282native/designs.json').read_bytes())
        lookup={(r['subject'],r['session'],7*r['run']+r['unit']):r for r in rows if r['dataset']==k}
        def choice(s,h,i):
            B,g,ids=book[i%50]
            r=lookup[s,h,i]
            d=np.flatnonzero(ids==r['symbol']).item()
            np.testing.assert_array_equal(B[:,d],r['target'])
            np.testing.assert_array_equal(B,bank[f'P{i%50:02}'].B)
            return d
        return [(choice(s,h,i),choice(s,h,i+50))for s,h,i in keys]
    data={}
    for f,b in tables(base,STUDIES[study]):
        d=unpack(b)
        data[f.split('/')[0]]=(d.condition.to_numpy(int).reshape(96,36)[:,0],d.is2back.to_numpy(int).reshape(96,36))
    values=[]
    for (s,i,j),u in zip(keys,obs,strict=True):
        cond,flag=data[s]
        a,b=int(cond[i]),int(cond[j])
        assert {a,b}=={0,1}
        for ix,r in [(a,i),(b,j)]:
            np.testing.assert_array_equal(flag[r],bank[u.display].B[:,ix])
        values.append((a,b))
    return values

def supervised(obs,codes,bank,combine=True):
    x=[];y=[]
    for u,(i,j) in zip(obs,codes,strict=True):
        d=bank[u.display]
        v=d.M@d.B
        if combine:
            x.append(u.x-u.z);y.append(v[:,i]-v[:,j])
        else:
            x.extend([u.x,u.z]);y.extend([v[:,i],v[:,j]])
    return train(np.vstack(x),np.concatenate(y))

def accuracy(y,which):
    mask=y==np.max(y)
    return mask[which]/mask.sum()

def profile(B,res,k,i,j,rsvp=False):
    """Orient with an independent sign anchor. Ignore norm of the unknown amplitude.
    k is a vector on features. Neither i nor j influences a candidate score.
    """
    t=B.T@(res@k)
    v=(B*B).sum(0)
    energy=np.maximum(0,v[:,None]+v[None,:]-2*B.T@B)
    np.fill_diagonal(energy,0)
    a=np.sqrt(energy)
    l=np.divide(t[:,None]-t[None,:],a,out=np.zeros_like(a),where=a>1.e-9)
    if not np.isfinite(l).all():raise ArithmeticError('bad profile')
    signed=l[i,j]
    if rsvp:
        assert {i,j}=={0,1}
        h=.5+.5*np.sign(signed)
        return dict(directed=h,opposite=1-h,first=h,second=h,alignment=signed,null_code=a[i,j]<=1.e-9)
    triu=np.triu_indices(len(t),1)
    q=np.abs(l[triu])
    u=(min(i,j),max(i,j));field=(triu[0]==u[0])&(triu[1]==u[1])
    unordered=(field&(q==q.max())).sum()/(q==q.max()).sum()if i!=j else np.nan
    opt=l==l.max()
    return dict(directed=accuracy(l,(i,j)),opposite=accuracy(l,(j,i)),
        first=opt[i].sum()/opt.sum(),second=opt[:,j].sum()/opt.sum(),
        unordered=unordered,alignment=signed,null_code=a[i,j]<=1.e-9)

def reference(base,source):
    file=base/f's287fits/{source}.npz'
    if not file.exists():raise ValueError('run the unlabeled fit first')
    with np.load(file,allow_pickle=False)as z:
        C=z['covariance']
        axes={k:z[k]for k in METHODS};stat={k:z[k+'_info']for k in METHODS}
    keys,u,d=read(base,source)
    y=labels(base,source,keys,u,d)
    f=supervised(u,y,d)
    axes['fixed']=anchor()
    axes['supervised']=f.w
    out=[];v=f.w/np.sqrt(f.w@C@f.w)
    for k,w in axes.items():
        q=w/np.sqrt(w@C@w)
        corr=q@C@v
        eigen,next_eigen,sign=stat.get(k,[np.nan]*3)
        out.append(dict(source=source,model=k,eval1=eigen,eval2=next_eigen,
            anchor_cosine=sign,supervised_cosine=corr,absolute=abs(corr),
            effect_snr=q@f.effect,retained_energy=corr**2))
    return pd.DataFrame(out),axes

def evaluate(base,source,destination,axes):
    rsvp=destination.startswith('rsvp')
    keys,obs,bank=read(base,destination)
    test=labels(base,destination,keys,obs,bank)
    rows=[]
    for (s,i,j),u,(a,b)in zip(keys,obs,test,strict=True):
        d=bank[u.display];B=d.M@d.B;z=u.x-u.z
        for k,w in axes.items():
            hit=profile(B,z,w,a,b,rsvp)
            rows.append(dict(source=source,destination=destination,person=s,index1=i,index2=j,
                model=k,**hit))
    return pd.DataFrame(rows)

def report(d,out):
    metrics=[k for k in ['directed','opposite','first','second','unordered','alignment']if k in d]
    key=['source','destination','model']
    parts=[]
    for label,q in [('all',d),('nonzero',d[~d.null_code]),('zero',d[d.null_code])]:
        means=q.groupby(key+['person'])[metrics].mean().groupby(key).mean()
        parts.append(means.join(q.groupby(key).agg(people=('person','nunique'),units=('index1','size'))).assign(subset=label).reset_index())
    s=pd.concat(parts,ignore_index=True)
    s.to_csv(out/'recovery.csv',index=False)
    print(s.query('subset=="all"').drop(columns=['units','people','subset','alignment','first','second']).round(5).to_string(index=False))
    effects=[]
    for (tr,te),r in d.groupby(['source','destination']):
        a=r.groupby(['person','model']).directed.mean().unstack()
        labels={'flat':.5 if te.startswith('rsvp')else 1/1024,'fixed':a.fixed,'shift':a['shift']}
        for label,z in labels.items():
            diff=(a.full-z).to_numpy()
            effects.append(dict(source=tr,destination=te,control=label,**describe(diff)))
    t=pd.DataFrame(effects)
    for k in ('p','sign_p'):t['holm_'+k]=holm(t[k])
    t.to_csv(out/'tests.csv',index=False)
    print(t[['source','destination','control','estimate','lo','hi','positive','negative','holm_p','holm_sign_p']].round(6).to_string(index=False))

def run(base,source,destination):
    out=ROOT/'results/S287';data=base/'s287out';data.mkdir(exist_ok=True)
    t,a=reference(base,source)
    print(t.round(5).to_string(index=False))
    t.to_csv(out/(source+'_axes.csv'),index=False)
    if destination=='axes':return
    d=evaluate(base,source,destination,a)
    d.to_csv(data/f'{source}-{destination}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    trials=[data/f'{s}-{t}.csv.gz'for s in ('spell17','rsvp1')for t in ('spell18','rsvp2')]
    if all(f.exists()for f in trials):report(pd.concat([pd.read_csv(f)for f in trials],ignore_index=True),out)
    else:
        print(d.groupby(['person','model']).directed.mean().groupby('model').mean())
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
