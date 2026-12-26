"""S396–7. Derive signed correlations from verified, unlinked calibration and test views.
Keep everything subject- or file-specific in private staging.
"""
import sys,io,json,zipfile
import numpy as np
from scipy.io import loadmat
from first_order import BASE,ROOT,PHASE
from appliance import streams,parse
from appliance_native import digest,sparse
from appliance_averages import bags
from appliance_eeg import center,route
from donor_boundary import permutation,issued_means
from noise_pretraining import features

OUT=BASE/'s396features'
CACHE=BASE/'s396cache'


def waveform_mean(win,w,ids,k):
    v=win.astype(float).reshape(len(win),16,25,31).mean(2)
    b=center(v[:,4:]-v[:,:4].mean(axis=1,keepdims=True))
    scale=np.median(np.abs(np.diff(b,axis=1)))
    if not scale>0:raise ValueError('no scale')
    z=b.reshape(len(b),-1)@w/scale
    a,_=route(z[None,:],ids[None,:],k)
    return a[0].mean(0)


def row(x,fr,view,key,w=None,times=None):
    ids=np.array(fr.digits)-1
    if view=='real':
        sums=bags(x,fr.ticks,ids,fr.k)
        if fr.phase=='Q':
            with np.load(BASE/'s383features'/fr.g/(fr.stream+'.npz'))as z:
                assert np.array_equal(z['sums'],sums)
        word=np.full(fr.k,np.nan)
    else:
        win=x[(times[:,None]+np.arange(-100,300))%len(x)]
        sums=issued_means(win,ids)
        word=waveform_mean(win,w,ids,fr.k)if w is not None else np.full(fr.k,np.nan)
    h,r=features(sums)
    return dict(key=fr.stream,num=fr.number,person=fr.person,phase=fr.phase,view=view,
        first=ids[0],last=ids[-1],cue=fr.cue-1,donor=key,wave=word,X=h,rank=r)


def extract_blob(items,b,src,rec,weights):
    h=src['source'][13]
    key=src['source'][0]
    fr=[f for f in parse(src)[0]if f.eligible]
    assert digest(b)==h and fr
    sx,tx=('sig','trig') if fr[0].phase=='C' else ('sig_vec','trigger')
    m=loadmat(io.BytesIO(b),variable_names=[sx,tx])
    x=np.ascontiguousarray(m[sx].T)
    t=m[tx].ravel()
    assert src['hashes']==[digest(x),digest(t)] and sparse(key,t)==src['clock']
    for f in fr:items.append(row(x,f,'real',key))
    if h not in rec:return
    f,own,q=rec[h]
    assert own.stream==key and f.person==own.person and f.phase=='Q' and f.stream!=key
    w=weights[str(f.person)]if weights is not None else None
    rel=np.array(f.ticks)-f.ticks[0]
    rng=np.random.default_rng(3870000+int.from_bytes(bytes.fromhex(h[:8]),'big'))
    assert rel[-1]+400<len(x)

    positions={'circular':rel+rng.integers(len(x)),
               'independent':rng.integers(len(x),size=len(rel)),
               'contiguous':rel+rng.integers(100,len(x)-rel[-1]-300+1)}
    for name,time in positions.items():items.append(row(x,f,name,key,w,time))


def arrays(g):
    files=sorted((OUT/g).glob('*.npz'))
    temp=[]
    for p in files:
        with np.load(p,allow_pickle=False)as a:temp.append(dict(a))
    return {k:np.concatenate([a[k]for a in temp])for k in temp[0]}


def main(g,seq):
    pool=list(streams(json.loads((BASE/'s281'/(g+'.json')).read_bytes())))
    req={q['source'][13]:q for q in pool if q['source'][0][4]in PHASE[g]and any(f.eligible for f in parse(q)[0])}
    rec=permutation(pool)
    out=OUT/g
    out.mkdir(parents=True,exist_ok=True);CACHE.mkdir(exist_ok=True)
    def path(j):return out/('%03d.npz'%int(j))
    if seq==['list']:
        a=json.loads((ROOT.parent/'scratch/drive/jobs'/('Appliance-'+g+'.json')).read_bytes())
        ii=[j for j,b in enumerate(a['groups'],1) if any(x['sha256']in req for x in b)
              and not path(j).is_file()]
        assert set(req).issubset({x['sha256']for b in a['groups']for x in b if x['length']==x['bytes']})
        print(json.dumps(ii))
        return
    if seq==['check']:
        z=arrays(g)
        pairs=[(f.stream,f.number)for q in req.values()for f in parse(q)[0]if f.eligible]
        on=z['view']=='real'
        assert sorted(zip(z['key'][on],z['num'][on]))==sorted(pairs)
        assert np.isfinite(z['X']).all()and len(set(z['view']))==4
        for view in ('circular','independent','contiguous'):
            ix=z['view']==view
            assert ix.sum()==len(rec)and set(z['key'][ix])==set(z['donor'][ix])==set(z['key'][on&(z['phase']=='Q')])
            assert (z['key'][ix]!=z['donor'][ix]).all()
            if g!='BS':assert np.isfinite(z['wave'][ix]).all()
        print(g,len(pairs),len(rec))
        return
    w=None
    if g!='BS':
        with np.load(BASE/'s387out'/g/'weights.npz')as z:w=dict(z)
    for j in seq:
        p=CACHE/('Appliance-%s-%04d.zip'%(g,int(j)))
        if path(j).exists():raise FileExistsError(path(j))
        rows=[]
        with zipfile.ZipFile(p)as z:
            m=json.loads(z.read('manifest.json'))
            assert int(j)==m['index']and m['code']=='Appliance-'+g
            for a in m['items']:
                h=a['sha256']
                if h in req:extract_blob(rows,z.read(a['member']),req[h],rec,w)
        assert rows
        tmp=path(j).with_suffix('.part')
        with tmp.open('wb')as f:np.savez_compressed(f,**{a:np.stack([r[a]for r in rows])for a in rows[0]})
        with np.load(tmp)as z:assert len(z['X'])==len(rows)and np.isfinite(z['X']).all()
        tmp.replace(path(j))
        assert p.parent==CACHE and not p.is_symlink()
        p.unlink()


if __name__=='__main__':main(sys.argv[1],sys.argv[2:])
