"""S355. Participant-specific products in four alternating-set tasks."""
from collections import Counter
from fractions import Fraction
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from replication_design import TASKS,SIG,frames,panel,source,BASE,ROOT
from pair_cycles import factor,signs
from clean_support import codes,simple
from stats_common import describe,holm

def records():
    d=source()
    data={k:frames(k,d)for k in TASKS}
    count=Counter(h for a in data.values()for h in a[['id','participant_id']].drop_duplicates().participant_id)
    assert sum(x==1 for x in count.values())==509
    for k,t in data.items():
        for p,(_,g)in enumerate(t.groupby('id')):
            u=g.participant_id.iloc[0];assert g['loc'].nunique()==1
            yield k,p,g.reset_index(drop=True),bool(g.Rt.any()),count[u]==1
def methods(x):
    z=factor(x,SIG);w=simple(x)
    if z.products:
        # Per product every physical combination receives the same
        # alternating weight. Share the unit response equally over
        # the complete alternatives present on this selection.
        u=np.zeros(len(x))
        for c in [0,1]:
            q=x[:,0]//2==c
            y,ix,n=np.unique(x[q],axis=0,return_inverse=True,return_counts=True)
            if len(y)!=16:continue
            u[q]=signs(x[q])/(4*z.products*n[ix.ravel()])
        assert abs(u[codes(x)==3].sum()-1.)<1.e-8
        return dict(ordinary=w,minimum=z.w,equal_product=u)
    return dict(ordinary=w)
def bias(x,w):
    # Sharp absolute bias for any ONE omitted-symbol nuisance ranging
    # from 0 to 1. Maximum over which symbol is omitted.
    return max(abs(np.bincount(np.unique(np.delete(x,j,axis=1),axis=0,
                 return_inverse=True)[1].ravel(),weights=w)).sum()/2 for j in range(4))

def rational_effects(x,y,scale):
    # Never turn an exactly tied correctness contrast into an apparent
    # sign. RT observations are integer milliseconds, midranks are half
    # integers before normalization. Use exact substituted ratios.
    q=y.astype(float)*scale
    assert np.allclose(q,np.rint(q),rtol=0,atol=1.e-10)
    u=np.rint(q).astype(np.int64)
    def totals(k):
        return np.bincount(k),np.bincount(k,weights=u).astype(np.int64)
    a=codes(x);c,t=totals(a);out={}
    if len(c)==4 and c.min():
        out['ordinary']=sum(Fraction(int(s*r),int(n)) for s,r,n in zip([1,-1,-1,1],t,c))/scale
    # Arrival of one complete product contributes information 16/S.
    k=(x[:,0]//2)*16+(x[:,0]%2)*8+(x[:,1]%2)*4+(x[:,2]%2)*2+(x[:,3]%2)
    c,t=totals(k)
    scores=[];info=[]
    for j in (0,16):
        r=c[j:j+16];v=t[j:j+16]
        if len(r)<16 or r.min()==0:continue
        sign=[1 if i.bit_count()%2==0 else -1 for i in range(16)]
        scores.append(sum(Fraction(int(s*z),int(n))for s,z,n in zip(sign,v,r))/(4*scale))
        info.append(1/sum(Fraction(1,int(n))for n in r))
    if scores:
        out['minimum']=sum(v*u for v,u in zip(scores,info))/sum(info)
        out['equal_product']=sum(scores)/len(scores)
    return {v:float(h)for v,h in out.items()}

def units():
    for k,p,g,reported,unique in records():
        x,j,sel=panel(g)
        r=g.latency.to_numpy(float);ok=g.correct.to_numpy()
        pos=ok&(r>0)
        rank=np.ones(len(g))
        if pos.any():rank[pos]=rankdata(r[pos])/pos.sum()
        d={'Rt':r,'Acc':ok,'Acc_Exploratory':ok,'raw':ok,'current':r,'both':r,'rank':rank}
        sel['rank']=sel['raw']
        for key,y in d.items():
            v=sel[key]
            if not v.any():continue
            a=x[v];z=y[j][v];weights=methods(a)
            exact=rational_effects(a,z,2*max(int(pos.sum()),1) if key=='rank'else 1)
            for name,w in weights.items():
                if w is not None:assert abs(exact[name]-w@z)<1.e-7
            for task,take in [('published',reported),('clock_clean',reported and not g.clock_issue.any()),
                              ('singleton',unique and key in ['raw','current','both','rank'])]:
                if not take:continue
                for tag,w in weights.items():
                    if w is None:continue
                    b=bias(a,w) if task=='published'and key in ('Rt','Acc')else np.nan
                    yield dict(study=k,person=p,site=g['loc'].iloc[0],sample=task,metric=key,method=tag,
                            n=len(z),effect=exact[tag],worst_lower_order=b,cost=len(w)*(w@w))
def aggregate(a,keys):
    return a.groupby(keys).agg(n=('person','size'),mean=('effect','mean'),median=('effect','median'),
         sd=('effect','std'),negative=('effect',lambda x:int((x<0).sum())),positive=('effect',lambda x:int((x>0).sum())),
         bias_bound=('worst_lower_order','mean'),cost=('cost','mean')).reset_index()
def run():
    out=ROOT/'results/S355';out.mkdir(exist_ok=True)
    dst=BASE/'s355out';dst.mkdir(exist_ok=True)
    a=pd.DataFrame(units())
    a.to_csv(dst/'units.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    keys=['study','sample','metric','method']
    t=aggregate(a,keys);t.to_csv(out/'effects.csv',index=False)
    f=a[(a['sample']=='published')&a.metric.isin(['Rt','Acc'])]
    aggregate(f,keys+['site']).to_csv(out/'sites.csv',index=False)
    assert f[f.method!='ordinary'].worst_lower_order.max()<1.e-8
    v=[];m=[]
    for (study,z),s in f.groupby(['study','metric']):
        q=s.pivot(index='person',columns='method',values='effect')
        assert q.notna().all().all()
        v.append(dict(study=study,metric=z,ordinary=q.ordinary.mean(),equal=q.equal_product.mean(),
                      **describe(q.minimum)))
        m.append(dict(study=study,metric=z,**describe(q.minimum-q.ordinary)))
    t=pd.DataFrame(v);assert len(t)==8 and t.n.sum()==978
    t['holm_sign_p']=holm(t.sign_p)
    t.to_csv(out/'tests.csv',index=False)
    pd.DataFrame(m).to_csv(out/'change.csv',index=False)
    print(t[['study','metric','n','estimate','lo','hi','negative','positive','ordinary','equal','holm_sign_p']].round(7).to_string(index=False))
    print('supported people, singletons')
    print(a[(a['sample']=='singleton')&(a.method=='minimum')].groupby(['study','metric']).size().unstack().to_string())
if __name__=='__main__':run()
