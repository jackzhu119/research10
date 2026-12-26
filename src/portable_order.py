"""S398. Fixed label-free extraction. Do not use file identifiers in matching."""
import numpy as np
import pandas as pd
import hashlib
import re
from first_order import BASE,tab
from epoch_reassembly import exact,approximate
from appliance_eeg import idx,interval,collect
from marker_masks import VIEWS,fetch
from household_controls import raw,first_axis

OUT=BASE/'s398out'


def observed(M,y,shuffle,first,path,reversed_input=False):
    n=len(M);k=M.shape[1]
    truth=np.arange(n)
    if reversed_input:truth=truth[::-1]
    origin=shuffle[first] if first is not None else -1
    res=dict(events=n,available=int(first is not None),origin=int(origin==truth[0]),
             found_path=int(path is not None),
             full=int(path is not None and np.array_equal(shuffle[path],truth)),
             last=int(origin==truth[-1]),first_chance=1/n)
    if 0<=y<k:
        mask=M[origin]if origin!=-1 else np.zeros(k,bool)
        res.update(hit_set=float(mask[y])if origin!=-1 else np.nan,
                set_size=mask.mean()if origin!=-1 else np.nan,
                logged=int(M[truth[0],y]),logged_size=M[truth[0]].mean(),
                choice=mask[y]/mask.sum() if mask.any()else 1/k,chance=1/k)
        if path is not None:
            phi=first_axis(M[shuffle[path]])
            res.update(axis=(phi[y]/phi.sum() if phi.sum()else np.nan))
    return res


def binary(g,signal,obs,labels,group,ix,path):
    uid=re.search(r'subject(\d+)/',path)if g=='EP'else re.search(r'Subject_(\d+)_',path)
    person=int(uid[1])
    tag=g if g=='EP' else g+'_'+re.search(r'_(FF|Inv)\d\.dat',path)[1]
    rate=obs['rate'];cz=list(obs['channels']).index('Cz')
    axis=np.arange(int(np.ceil(-rate*.2)),int(np.ceil(rate*.6)))
    rng=np.random.default_rng(398000+int(hashlib.sha256(path.encode()).hexdigest()[:8],16))
    rows=[]
    for j,s in enumerate(labels['status']):
        hi=obs['tick'][obs['trial']==j]
        M=obs['mask'][obs['trial']==j].astype(bool)
        q=labels['cue'][j] if s=='usable' else -1
        ok=(hi+axis[0]>=0)&(hi+axis[-1]<len(signal))
        a=hi[ok]
        if len(a)<2:continue
        v=signal[a[:,None]+axis,cz].astype(float)
        v=(v-v[:,axis<0].mean(1,keepdims=True)).astype('float32')
        perm=rng.permutation(len(a))
        # Nothing except the shuffled waveforms enters exact().
        order,starts,ticks=exact(v[perm])
        first=order[0]if order is not None else None
        info=observed(M[ok],q,perm,first,order)
        lag_ok=int(ticks is not None and np.array_equal(ticks,a-a[0]) and info['full'])
        rows.append(dict(tag=tag,phase='all',condition='single',person=person,trial=j,
          view='real',method='native_Cz',actual=len(hi),starts=len(starts),timing=lag_ok,
          first_retained=int(ok[0]),maxlag=np.diff(a).max(),eligible=int(np.diff(a).max()<=len(axis)//2),
          **info))
    if not rows:return
    OUT.mkdir(exist_ok=True)
    dest=OUT/(group+'-%03d.csv'%ix)
    temp=dest.with_suffix('.partial')
    pd.DataFrame(rows).to_csv(temp,index=False)
    temp.replace(dest)

def episodes(g):
    if g in ('EP','SP'):
        for m,t,A,X,ok in raw(g):
            if ok.sum()<2:continue
            yield dict(tag=m['tag'],phase='all',condition='single',person=m['person'],actual=len(A),first_retained=int(ok[0])),X[ok],A[ok],m['cue'] if m['status']=='usable'else -1
    elif g in ('DL','EL','TV','BS'):
        a=collect(g,['key','person','phase','cue','digits','flash'])
        # Lee has O1/O2 in place of lateral PO channels.
        ix=[5,16,24,25,26,28,30,29]
        k=6 if g=='BS' else 4
        for i in np.flatnonzero(a.phase=='Q'):
            yield dict(tag=g,phase='all',condition='single',person=a.person[i],actual=a.digits.shape[1],
                       first_retained=1),a.flash[i,:,6:22][:,:,ix].astype(float),np.eye(k,dtype=bool)[a.digits[i]],a.cue[i]
    else:
        source=None
        for m,A,shape in fetch(g):
            if m['file_hash']!=source:
                source=m['file_hash']
                z=VIEWS/m['folder']/('%03d'%m['index'])
                with np.load(str(z)+'-x.npz')as w:x,ok=w['x'],w['supported']
                with np.load(str(z)+'-s.npz')as w:trial=w['trial']
            cut=trial==m['trial']
            support=ok[cut]
            if support.sum()<2:continue
            yield dict(tag=g,phase=m['phase'],condition=m['condition'],person=m['person'],
                 actual=len(A),first_retained=int(support[0])),x[cut&ok].astype(float),A[support].astype(bool),m['cue']if m['status']=='usable' else -1


def coarse(g):
    rows=[]
    rng=np.random.default_rng(398)
    for j,(m,x,M,y) in enumerate(episodes(g)):
        assert x.shape[1:]==(16,8)and np.isfinite(x).all()
        perm=rng.permutation(len(x))
        q=x[perm]
        for name,b in [('real',q),('reversed',q[:,::-1]),('noise',rng.normal(size=q.shape))]:
            for method,lags in [('short',range(1,5)),('half',range(1,9))]:
                first,path=approximate(b,lags)
                res=observed(M,y,perm,first,path,name=='reversed')
                rows.append(dict(**m,number=j,view=name,method=method,**res))
    OUT.mkdir(exist_ok=True)
    d=pd.DataFrame(rows)
    d.to_csv(OUT/(g+'_coarse.csv'),index=False)
    print(g,d[(d['view']=='real')].groupby('method')[['origin','full','choice','logged']].mean().round(4).to_string(),flush=True)


def summary(groups):
    results=[];count=[]
    for g in groups:
        f=pd.read_csv(OUT/(g+'_coarse.csv'))
        if g in ('EP','SP'):
            a=[p for p in OUT.glob(g+'-*.csv')if not p.name.startswith(g+'-00')]
            assert len(a)==(192 if g=='EP'else 60)
            n=pd.concat([pd.read_csv(p)for p in a],ignore_index=True)
            assert len(n)*6==len(f)
            f=pd.concat([f,n],ignore_index=True)
        for (tag,phase,cond,view,method),v in f.groupby(['tag','phase','condition','view','method']):
            base=dict(tag=tag,phase=phase,condition=cond,view=view,method=method)
            count.append(dict(**base,blocks=len(v),people=v.person.nunique(),events=v.events.sum(),
                      logged_events=v.actual.sum(),first_supported=v.first_retained.sum(),
                      available=int(v.available.sum()),recovered=int(v.origin.sum()),full=int(v.full.sum()),
                      axes=v['axis'].count() if 'axis'in v else 0,
                      timing=v.timing.sum(min_count=1) if 'timing'in v else np.nan,
                      lag_eligible=v.eligible.sum(min_count=1) if 'eligible'in v else np.nan))
            for name in ['origin','first_chance','full','last','choice','chance','hit_set','set_size','logged','logged_size','axis']:
                if name not in v:continue
                r=v.groupby('person')[name].mean().dropna()
                if len(r):
                    results.append(dict(**base,stat=name,people=len(r),blocks=v[name].count(),
                        **interval(r.to_numpy(),idx(tag,[tag]*len(r),seed=398))))
    tab(398,'coverage',count);tab(398,'readout',results)


if __name__=='__main__':
    import sys
    if sys.argv[1]=='summary':summary(sys.argv[2:])
    else:
        for g in sys.argv[1:]:coarse(g)
