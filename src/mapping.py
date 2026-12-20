"""Fixed, event-relative controller proxies and their assignment swap (S14)."""
from pathlib import Path
import sys,hashlib
import pandas as pd
import numpy as np
from stats_common import describe,holm

def fields(root):
    frames=[]
    for num,path in enumerate(sorted(root.glob('P*/*.npz'))):
        with np.load(path) as a:
            p,v,t,r=[a[k].item() for k in ('person','session','task','run')]
            if (p,v) in [(9,2),(20,3)] and t in ('MIOSA1','MIOSA2'):continue
            y=a['Y'];u=a['U'];A=a['power'][:,0]
            assert np.isfinite(A).all() and A.min()>0
            assert np.all(np.diff(a['latency'])-a['duration'][:-1]==4000)
            assert a['channels'].tolist()==['C3','C4','P3','P4','PZ','POZ','FP1-FP2','F7-F8']
            w=np.where((u!=0)&((y<=2)!=(u<=2)),np.where(u%2,1,-1),0)
            axis=np.where(y<=2,'y','x')
            use_mi=((axis=='x')&(t=='MIOSA1'))|((axis=='y')&(t=='MIOSA2'))|(t=='MI')
            d=dict(person=p,visit=v,task=t,run=r,file=num,Y=y,U=u,W=w,axis=axis,slot=np.arange(1,len(y)+1),
                role=np.where(use_mi,'MI','OSA'))
            for b in range(3):
                c3,c4,p3,p4,pz,poz,fp,f=np.log(A[:,:,b]).T
                mi=np.where(axis=='x',c4-c3,-c3-c4)
                osa=np.where(axis=='x',p3-p4,-pz-poz)
                d['assigned'+str(b)]=np.where(use_mi,mi,osa)
                d['exchanged'+str(b)]=np.where(use_mi,osa,mi)
            frames.append(pd.DataFrame(d))
    d=pd.concat(frames,ignore_index=True)
    assert d[d.task.isin(['MIOSA1','MIOSA2'])].file.nunique()==73*2*3
    return d

def compare(d,lag=0,band=0,sign_only=False,fix_w=False):
    m=d.copy()
    group=['file','Y']
    m['signal']=m['assigned'+str(band)]
    m['alternative']=m['exchanged'+str(band)]
    if lag:
        g=m.groupby('file')
        m['refY']=g.Y.shift(lag)
        m['refW']=g.W.shift(lag)
        m['signal']=g['assigned'+str(band)].shift(lag)
        m['alternative']=g['exchanged'+str(band)].shift(lag)
        m=m[m.refY.le(2).eq(m.Y.le(2))&m.refY.notna()]
        group+=['refY']
        if fix_w:group+=['refW']
    if sign_only:m=m[m.W!=0]
    a=m.merge(m,on=group,suffixes=('','_negative'))
    a=a[a.W>a.W_negative].copy()
    assert (a.axis==a.axis_negative).all()
    assert (a.person==a.person_negative).all()
    if lag and fix_w:a['refW_negative']=a['refW']  # exact matching makes the endpoint control a tie
    for k in ['signal','alternative']+(['refW'] if lag else []):
        a[k]=50*(1+np.sign(a[k]-a[k+'_negative']))
    a['advantage']=a.signal-a.alternative
    a['above_half']=a.signal-50
    a['same_half']=(a.slot<=12)==(a.slot_negative<=12)
    return a

def main(root,out):
    d=fields(root)
    rows=[];support=[]
    swap=d[d.task.isin(['MIOSA1','MIOSA2'])]
    def summarize(tag,a):
        if not len(a):return
        support.append(dict(scope=tag,n=len(a),distinct_files=a.file.nunique(),people=a.person.nunique()))
        cols=['signal','alternative','advantage','above_half']+(['refW'] if 'refW' in a else [])
        p=a.groupby('person')[cols].mean()
        for k in cols:
            main=(tag=='current' and k in ('above_half','advantage')) or (tag=='prior' and k=='advantage')
            null=50 if k in ('signal','alternative','refW') else 0
            rows.append(dict(scope=tag,metric=k,primary=main,comparisons=len(a),null=null,**describe(p[k],null=null)))
    for lag,label in [(0,'current'),(1,'prior'),(-1,'following')]:
        a=compare(swap,lag)
        summarize(label,a)
        summarize(label+'/within_half',a[a.same_half])
        summarize(label+'/sign_only',compare(swap,lag,sign_only=True))
        for k in ['axis','task','role','visit']:
            for val,g in a.groupby(k):
                summarize(label+'/'+str(k)+'='+str(val),g)
        if lag:summarize(label+'/fixed_W',compare(swap,lag,fix_w=True))
        for b in [1,2]:summarize(label+'/band='+['','8-30','18-26'][b],compare(swap,lag,band=b))
        for task in ['MI','OSA']:summarize(label+'/pure='+task,compare(d[d.task==task],lag))
    a=pd.DataFrame(rows)
    assert a.primary.sum()==3
    a.loc[a.primary,'holm']=holm(a.loc[a.primary,'p'])
    out.mkdir(exist_ok=True,parents=True)
    a.to_csv(out/'estimates.csv',index=False)
    pd.DataFrame(support).to_csv(out/'coverage.csv',index=False)
    print(a[(a.scope.isin(['current','prior','following','prior/fixed_W','current/sign_only','current/axis=x','current/axis=y','current/pure=MI','current/pure=OSA']))&(a.metric.isin(['signal','advantage','refW'])|a.primary)][['scope','metric','comparisons','n','estimate','lo','hi','positive','holm']].round(3).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
