"""S480. Restore one verified batch at a time. No target indicators enter the detector."""
import hashlib,io,sys,zipfile,re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from first_order import BASE,tab
from marker_views import HOME,CFG,SOURCE,schedule
from expanded_views import gap_groups,physical_groups,RAW
from dual_views import HOME as PAIR,starts,grouping
from bin_control import sensor,simulation,physical,fixed_map,graph
from rotation_decomposition import save

STORE=BASE/'s480views'
SINGLE=('bi2012','bi2013','bi2014','bi2015','vr')
BOTH=('bi2014b','bi2015b')
BATCHES=dict(zip(SINGLE+BOTH,[7,37,16,11,7,10,11]))


def locations(g,u):
    folder=(SOURCE if g in ('bi2012','bi2014','bi2015')else RAW)/g/u
    lookup={}
    for file in sorted(folder.glob('*')):
        if file.suffix.lower()=='.mat':
            names=[file.name]
        elif file.suffix.lower()=='.zip':
            with zipfile.ZipFile(file)as p:
                names=[n for n in p.namelist()if n.lower().endswith('.mat')and '__MAC'not in n]
        else:continue
        who=int(re.search(r'(?:subject|group)_?(\d+)',file.name,re.I)[1])
        for n in names:
            if (who,n)in lookup:raise ValueError('ambiguous archive')
            lookup[who,n]=file
    if not lookup:raise ValueError('no source files')
    return lookup


def matrix(p,n,g,r):
    if p.suffix.lower()=='.mat':
        m=loadmat(p)
    else:
        with zipfile.ZipFile(p)as pack:
            m=loadmat(io.BytesIO(pack.read(n)))
    A,=[v for k,v in m.items()if not k.startswith('_')and isinstance(v,np.ndarray)
                            and v.ndim==2 and max(v.shape)>5000]
    def digest(s):return hashlib.sha256(np.ascontiguousarray(s)).hexdigest()
    if g in ('bi2013','vr'):assert digest(A)==r.matrix
    if A.shape[0]<A.shape[1]:A=A.T
    if g in BOTH:
        assert digest(A[:,1:33])==r.eeg1 and digest(A[:,33:65])==r.eeg2
    if len(A)!=r.samples:raise ValueError('different recording')
    return A


def inputs(g,A):
    if g in BOTH:
        t,_,end,_=starts(A[:,65].astype(int))
        jr,_=grouping(t,end)
        return 512,14,(A[:,1:33],A[:,33:65]),t[jr]
    fs,n,cz=CFG[g]
    if g=='bi2013':
        t=np.flatnonzero(np.isin(A[:,16],[33285,33286]))
        groups,_=gap_groups(t)
        X=A[:,:16]
    elif g=='vr':
        v=np.where(np.isfinite(A[:,17]),A[:,17],0).astype(int)
        t=np.flatnonzero(np.isin(v//20,[1,2,3,4])&(v%20<6))
        groups,_=physical_groups(t,np.flatnonzero(v==100),np.flatnonzero(v==102))
        X=A[:,1:17]
    else:
        t,jr,_,_=schedule(g,A[:,-2].astype(int),fs)
        return fs,cz,(A[:,1:n+1],),t[jr]
    jr=np.asarray([r[0]for r in groups],dtype=int).reshape(-1,12)
    return fs,cz,(X,),t[jr]


def edge_counts(d,e,h):
    return {h+'_edges':int((d>0).sum()),h+'_different':int(np.sum(d!=e)),
            h+'_spurious':int(((d>0)&(d!=e)).sum())}


def process(g,u,r,where,ref):
    key=r.source if g in BOTH else r.key
    who=int(r.pair if g in BOTH else r.person)
    with np.load(ref/(key+'.npz'),allow_pickle=False)as z:
        if not z.files:
            if r.valid_eeg!=0:raise ValueError('source absent')
            return None
        ix=z['ordinal']
        old=z['post']
        native=z['ticks'][ix]if g in BOTH else z['gaps']
        prior=None if g in BOTH else z['links']
    if g in SINGLE:old=old[:,None]
    assert old.shape[0]==len(ix)
    if not len(ix):return None
    a=matrix(where[who,r.file],r.file,g,r)
    rate,cz,heads,t=inputs(g,a)
    t=t[ix]
    if g in BOTH:np.testing.assert_array_equal(t,native)
    else:np.testing.assert_array_equal(np.diff(t,axis=1)/rate,native)
    width=fixed_map(rate)[1][-1]
    rng=np.random.default_rng([480]+list((g+':'+key).encode()))
    results=[];tracks=[]
    for j,onset in enumerate(t):
        order=rng.permutation(12)
        raw=[sensor(X,onset,rate,cz,order)for X in heads]
        post,wave,G,H,err=[np.stack(row)for row in zip(*raw)]
        W,U=simulation(onset,rate,order,rng)
        expected=physical(onset,rate)
        assert G.shape==(len(heads),12,12)
        if prior is not None:
            np.testing.assert_array_equal(graph(G[0],width),prior[j])
        maxnative=float(abs(post-old[j]).max())
        scaled=err.max()
        assert scaled<1.e-12 and np.isfinite(maxnative)
        rec=dict(width=width,fs=rate,groups=1,sensors=len(heads),events=12*len(heads),
                 physical_edges=int(np.sum(expected>0)),copies=G.size,
                 restored=len(heads),equal_features=post.size,raw_order_err=scaled,
                 native_difference=maxnative,native_changed=int((old[j]!=post).sum()),
                 **edge_counts(G,expected,'real'),**edge_counts(H,expected,'changed'),
                 **edge_counts(W,expected,'white'),**edge_counts(U,expected,'changed_white'))
        rec['groups_edges']=int((expected>0).any())
        rec['changed_any']=int((H>0).any())
        rec['paired_mismatch']=int(not np.array_equal(G[0],G[-1]))
        rec['real_inexact']=int((G!=expected).any())
        results.append(rec)
        tracks.append(dict(ticks=onset,post=post,wave=wave,D=G,changed=H,gaussian=W,
                           gaussian_changed=U))
    # Keep only the blind views with corresponding original row ordinals.
    path=STORE/g/u/(key+'.npz')
    values={name:np.stack([v[name]for v in tracks]) for name in tracks[0]}
    for name in ('D','changed','gaussian','gaussian_changed'):
        values[name]=values[name].astype('int16')
    save(path,ordinal=ix,**values)
    q=reduce_rows(pd.DataFrame(results))
    return dict(release=g,source=key,unit=who,**q)


def reduce_rows(data):
    out={}
    for key,v in data.items():
        if key in ('release','source','unit'):continue
        if key in ('width','fs'):
            assert v.nunique()==1
            out[key]=int(v.iloc[0])
        elif key in ('native_difference','raw_order_err'):out[key]=float(v.max())
        else:out[key]=int(v.sum())
    return out


def run(g,i):
    assert 1<=i<=BATCHES[g]
    u='%02d'%i
    ref=(PAIR if g in BOTH else HOME)/g/u
    savefile=STORE/g/u/'checks.csv'
    if savefile.is_file():return
    where=locations(g,u)
    table=pd.read_csv(ref/'recordings.csv')
    rows=[]
    for r in table.itertuples():
        m=process(g,u,r,where,ref)
        if m is not None:rows.append(m)
    result=pd.DataFrame(rows)
    expected=(table.groups-table.no_eeg).sum()if g in BOTH else table.valid_eeg.sum()
    assert result.groups.sum()==expected
    savefile.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(savefile.with_suffix('.part'),index=False)
    savefile.with_suffix('.part').replace(savefile)
    print(g,i,len(rows),expected,'native',result.native_difference.max(),'reversed',result.restored.sum())


def aggregate():
    rows=[]
    for g,n in BATCHES.items():
        paths=sorted((STORE/g).glob('??/checks.csv'))
        assert len(paths)==n
        data=pd.concat([pd.read_csv(p)for p in paths],ignore_index=True)
        assert not data.source.duplicated().any()
        result=dict(release=g,batches=n,streams=len(data),units=data.unit.nunique(),**reduce_rows(data))
        rows.append(result)
    df=pd.DataFrame(rows)
    tab(480,'replay',df)
    print(df[['release','groups','sensors','events','physical_edges','real_edges','real_different',
              'changed_edges','white_different','changed_white_edges','raw_order_err','native_difference']].to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='summary':aggregate()
    else:run(sys.argv[1],int(sys.argv[2]))
