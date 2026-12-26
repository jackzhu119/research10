"""S331. Native chronology, full item identifiers and conditional-order eligibility."""
from pathlib import Path
import re,sys,os,collections
import numpy as np
import pandas as pd
from scipy.io import loadmat
from replay_inputs import verify,pin
from order_records import name,part,N,ROOT
from speed_windows import NAMES

def align(labels,n=72,r=72):
    """Every path with r ordered panels each containing all n items.

    Every path uses len(labels)-r*n extra observations in total. Retain
    only intact panels with unique boundaries on every feasible path.
    No signals enter the alignment. Never infer an unobserved reading.
    """
    q=np.asarray(labels,int)
    assert q.min()>=0 and q.max()<n
    e=len(q)-n*r
    if e<0:return 0,{},[]
    reach=[{0:1}];links=[]
    prefix=np.vstack([np.zeros(n,int),np.eye(n,dtype=int)[q].cumsum(axis=0)])
    for j in range(r):
        edges=[];nxt=collections.Counter()
        for i in reach[-1]:
            for h in range(i,e+1):
                if np.all(prefix[(j+1)*n+h]-prefix[j*n+i]>0):
                    nxt[h]+=reach[-1][i];edges.append((i,h))
        reach.append(dict(nxt));links.append(edges)
    if e not in reach[-1]:return 0,{},[]
    live={e};idx={};counts=[]
    for j in reversed(range(r)):
        v=[(i,h)for i,h in links[j]if h in live]
        live={i for i,_ in v};counts.append(len(v))
        if len(v)==1 and v[0][0]==v[0][1]:
            idx[j]=j*n+v[0][0]+np.arange(n)
    assert live=={0}
    if idx:
        row=np.stack(list(idx.values()))
        assert (np.sort(q[row])==np.arange(n)).all()
        assert len(np.unique(row))==row.size
    return reach[-1][e],idx,counts[::-1]
def kaneshiro(path):
    t=loadmat(path,variable_names=['exemplarLabels','categoryLabels','Fs','T','N'],squeeze_me=True)
    y=t['exemplarLabels'].astype(int)-1
    assert np.array_equal(t['exemplarLabels'],y+1)and t['Fs']==62.5
    a,idx,c=align(y)
    names=sorted(idx)
    z=np.stack([idx[j]for j in names])if names else np.empty((0,72),int)
    return dict(stimulus=y.astype('i2'),category=t['categoryLabels'].astype('i2'),
            sequence=np.array(names,dtype='i2'),index=z,paths=str(a),support=np.array(c,dtype='i4'))
def original(path):
    d=kaneshiro(path)
    v=loadmat(path,variable_names=['X_3D'],squeeze_me=True)['X_3D']
    t=np.arange(32)*16
    assert v.shape==(124,32,len(d['stimulus']))and np.isfinite(v).all()
    d.update(post=v[:,(t>=80)&(t<240)].mean(1,dtype='f8').T,epoch_ms=t)
    return d

def header(f):
    fields={}
    for line in f.read_text(encoding='utf-8-sig').splitlines():
        if '='in line and not line.startswith(';'):
            k,v=line.split('=',1);fields.setdefault(k,v)
    for k,v in dict(SamplingInterval='1000',BinaryFormat='IEEE_FLOAT_32',DataFormat='BINARY',
                    DataOrientation='MULTIPLEXED').items():assert fields[k]==v
    n=int(fields['NumberOfChannels']);assert n in (63,127)
    row=[fields[f'Ch{j}'].split(',')for j in range(1,n+1)]
    names=[v[0]for v in row];assert len(names)==len(set(names))
    ix=np.array([names.index(a)for a in NAMES])
    gain=np.array([float(row[j][2])for j in ix])
    assert all(row[j][3]=='µV'for j in ix)and np.all(gain>0)
    return n,ix,gain
def read_native(b,k,p):
    q=b/'s330meta'/k
    vh=q/p.replace('_eeg.eeg','_eeg.vhdr');vm=vh.with_suffix('.vmrk')
    ev=q/p.removeprefix('sourcedata/').replace('_eeg.eeg','_events.tsv')
    n,ix,gain=header(vh)
    assert n==(63 if k=='nm000232'else 127)
    d=pd.read_csv(ev,sep='\t')
    m=[z.split('=',1)[1].split(',')for z in vm.read_text(encoding='utf-8-sig',errors='replace').splitlines()if re.match('^Mk[0-9]+=',z)]
    stamp=dict(header=pin(vh.read_bytes()),markers=pin(vm.read_bytes()),events=pin(ev.read_bytes()))
    if k=='nm000232':
        tokens=[row for row in m if row[0]=='Stimulus']
        a=np.asarray([int(row[2])-1 for row in tokens])
        val=np.array([int(row[1].strip().removeprefix('S').strip())for row in tokens])
        assert np.array_equal(d['sample'],a)and np.array_equal(val,d.value)
        assert np.allclose(d.onset*1000,a,atol=1.e-6,rtol=0)
        y=val-1
        assert np.array_equal(d.trial_type=='target',y==254)
        size=20
        design=dict(target=y==254,soa_ms=np.full(len(d),200,dtype='i2'))
        assert len(d)==4080 and np.array_equal(d.img_in_sequence.values.reshape(-1,20),np.tile(np.arange(1,21),(204,1)))
        assert d.groupby(['block','sequence']).size().eq(20).all()
        assert np.unique(np.c_[d.block,d.sequence].reshape(-1,20,2)[:,0],axis=0).shape[0]==204
    else:
        a=np.asarray([int(row[2])-1 for row in m if row[0]=='Event'and row[1].replace(' ','')=='E1'])
        assert np.array_equal(d.onset.to_numpy(float)*4-4,a)
        assert np.array_equal(d.eventnumber,np.arange(len(d)))
        y=d.stimnumber.to_numpy(int)
        size=60 if k=='on004252'else 190
        assert (np.sort(y.reshape(-1,size))==np.arange(size)).all()
        label=d.istarget.to_numpy()
        assert np.isin(label,[0,1]).all()
        design=dict(target=label.astype(bool),soa_ms=np.rint(d.soaduration*1000).to_numpy('i2'))
        whole=120 if size==60 else 190
        assert (d.presentationnumber.to_numpy(int).reshape(-1,whole)==np.arange(whole)).all()
        assert np.all(np.ptp(d.sequencenumber.to_numpy(int).reshape(-1,whole),axis=1)==0)
        z=d.rotationnumber if size==60 else d.stimulus_idx
        design['variant']=z.to_numpy('i2')
        assert design['variant'].min()>=0 and design['variant'].max()<(8 if size==60 else 10)
    assert np.all(np.diff(a)>0)
    idx=np.arange(len(a)).reshape(-1,size)
    assert (np.ptp(design['soa_ms'][idx],axis=1)==0).all()
    return dict(**stamp,**design,stimulus=y.astype('i2'),marker=a,index=idx,channels=np.array(NAMES)),(n,ix,gain)

def summarize(d,k):
    y=d['stimulus'];u=d['index'];n=len(u)
    if k=='nm000263':
        return dict(displays=len(y),panels=n,distinct=len(set(map(tuple,y[u]))),lost=72-n,paths=int(d['paths']))
    a=d['marker'];t=d['target']
    nontarget=n
    if k=='nm000232':
        h=u.reshape(-1,10);w=np.sort(y[h])
        nontarget=int(((w[:,-1]<200)&(np.diff(w)>0).all(1)).sum())
    v=dict(displays=len(a),panels=n,distinct=len(set(map(tuple,y[u]))),eligible=nontarget,
           target=int(t.sum()),early=int(a.min()),min_isi=int(np.diff(a[u]).min()),max_isi=int(np.diff(a[u]).max()))
    if k=='on004252':
        t=d['soa_ms'][u[:,0]]
        table={tuple(y[r]):r for r in u[t==50]}
        h=u[t==200]
        c=np.stack([table[tuple(y[r])]for r in h])
        assert len(table)==len(c)==120 and np.array_equal(d['variant'][h],d['variant'][c])
        v['same_orientation']=int(len(c))
        v['different_flag']=int(np.sum(d['target'][h]!=d['target'][c]))
    return v

def bins(X,marker,ix,gain):
    """Accumulate 25 contiguous 40 ms bins without resampling."""
    if marker[0]<400 or marker[-1]+600>len(X):raise ValueError('boundary')
    out=np.empty((len(marker),25,len(ix)),np.float32)
    for i in range(0,len(out),128):
        q=marker[i:i+128,None]+np.arange(-400,600)
        z=X[q[:,:,None],ix].reshape(len(q),25,40,len(ix))
        out[i:i+128]=z.mean(axis=2,dtype='f8')*gain
    assert np.isfinite(out).all()
    means={}
    for key,j in [('pre',slice(5,10)),('early',slice(0,5)),('post',slice(12,16))]:
        means[key]=out[:,j].mean(1,dtype='f8')
        for h in [0,len(out)//2,len(out)-1]:
            a=marker[h]-400
            np.testing.assert_allclose(means[key][h],X[a+40*j.start:a+40*j.stop,ix].mean(0,dtype='f8')*gain,
                    rtol=2.e-6,atol=5.e-5)
    return dict(series=out,**means)
def extract(b,k,j):
    src=b/name(k,j);out=b/'s331features'/name(k,j)
    out.mkdir(exist_ok=True,parents=True)
    logs=[]
    for i,r in enumerate(part(b,k,j)):
        p=r['file'];f=src/k/p;h=verify(f,r)
        if k=='nm000263':
            d=original(f)
        else:
            d,(n,ix,gain)=read_native(b,k,p)
            x=np.memmap(f,dtype='<f4',mode='r').reshape(-1,n)
            d.update(bins(x,d['marker'],ix,gain))
        d['raw']=h
        file=out/f'record-{i}.npz';np.savez_compressed(file,**d)
        with np.load(file,allow_pickle=False)as v:
            for t,w in d.items():np.testing.assert_array_equal(v[t],w)
        logs.append(dict(dataset=k,batch=j,record=i,source=h,feature=pin(file.read_bytes()),**summarize(d,k)))
    pd.DataFrame(logs).to_csv(out/'shape.csv',index=False)
    print(k,j,'extracted',len(logs),sum(v['displays']for v in logs),sum(v['panels']for v in logs),flush=True)
def inspect(b):
    logs=[]
    for k in ['nm000232','on004252','on007964']:
        for j in range(1,N[k]+1):
            for i,r in enumerate(part(b,k,j)):
                d,meta=read_native(b,k,r['file'])
                logs.append(dict(dataset=k,batch=j,record=i,**summarize(d,k)))
    a=pd.DataFrame(logs)
    d=b/'s331design';d.mkdir(exist_ok=True)
    a.to_csv(d/'meta.csv',index=False)
    out=ROOT/'results/S331';out.mkdir(exist_ok=True)
    aggregate(a).to_csv(out/'native_design.csv')
    print(aggregate(a).to_string())
def aggregate(t):
    names={'displays':'sum','panels':'sum','distinct':'sum','eligible':'sum','target':'sum','early':'min','min_isi':'min',
           'max_isi':'max','lost':'sum','same_orientation':'sum','different_flag':'sum'}
    x=t.groupby('dataset')
    out=x.agg(batches=('batch','nunique'),records=('batch','size'))
    for key,how in names.items():
        if key in t:out[key]=x[key].sum(min_count=1)if how=='sum'else x[key].agg(how)
    return out
def finish(b,k):
    t=pd.concat([pd.read_csv(b/'s331features'/name(k,j)/'shape.csv')for j in range(1,N[k]+1)])
    assert len(t)==t.source.nunique()==t.feature.nunique()
    a=aggregate(t)
    if k!='nm000263':
        pre=pd.read_csv(ROOT/'results/S331/native_design.csv',index_col=0)
        pd.testing.assert_frame_equal(a,pre.loc[[k],a.columns],check_dtype=False)
    a.to_csv(ROOT/f'results/S331/{k}.csv')
    print(a.to_string())
if __name__=='__main__':
    b=Path(sys.argv[1])
    if sys.argv[2]=='inspect':inspect(b)
    elif sys.argv[2]=='summary':finish(b,sys.argv[3])
    else:extract(b,sys.argv[2],int(sys.argv[3]))

