"""Independent S12–14 verification. No imports from the production analyses.
Stieger: deserialize MATLAB structs with SciPy. Forenzo: read the run cache and
test native HDF5 against independent spectral projection when available.
Counts and all expectations below use explicit ordered pairs of different rows.
"""
import sys,hashlib,json,re
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict,Counter
from itertools import combinations,product,groupby
from io import BytesIO
import numpy as np
import pandas as pd
import h5py
from scipy.io import loadmat
from scipy.stats import t
POS={1:1,2:-1,3:1,4:-1}
X={1,2}
Y={3,4}
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get_stieger(archive):
    with ZipFile(archive) as z:
        names=sorted(s for s in z.namelist() if s.endswith('.TrialData'))
        assert len(names) in (248,350)
        for s in names:
            p,v=map(int,re.findall(r'\d+',s))
            b=z.read(s)
            head=b'MATLAB 5.0 MAT-file, R10'.ljust(116)+bytes(8)+b'\0\1IM'
            assert b[40:48]==b'\1'+bytes(7)
            a=loadmat(BytesIO(head+b[:40]+b'\1\0\1\0T\0\0\0'+b[48:]),struct_as_record=False,squeeze_me=True)['T']
            for r,chunk in groupby(a,key=lambda q:int(q.runnumber)):
                rows=list(chunk)
                if rows[0].tasknumber!=3:continue
                assert len(rows)==25 and all(k.tasknumber==3 for k in rows)
                y=[int(k.targetnumber) for k in rows]
                u=[0 if np.isnan(k.targethitnumber) else int(k.targethitnumber) for k in rows]
                yield p,v,'MI',r,y,u,None
def native_projection(src,a):
    # Complex scalar products in the time domain, not rfft.
    with h5py.File(src,'r') as f:
        e=f['eeg']
        labs=[''.join(map(chr,f[k][:].flatten())).upper() for k in e['labels'][:].ravel()]
        eeg=e['data'][:]
        lat=np.array([int(f[k][:].item()) for k in e['event/latency'][:].ravel()])
        lens=np.array([int(f[k][:].item()) for k in e['event/duration'][:].ravel()])
        for key,vals in [('Y',e['targets'][:].ravel()),('U',e['results'][:].ravel()),('result',e['outcome'][:].ravel()),('latency',lat),('duration',lens)]:
            np.testing.assert_array_equal(a[key],vals)
        proj=np.zeros((68,6))
        for j,s in enumerate(['C3 FC3 C5 CP3 C1','C4 FC4 C2 CP4 C6','P3 CP3 PO3 P1 P5','P4 CP4 PO4 P6 P2','PZ P1 P2 POZ CPZ','POZ PZ OZ PO4 PO3']):
            proj[[labs.index(k) for k in s.split()],j]=[1,-.25,-.25,-.25,-.25]
        idx=np.arange(1000)
        bins=np.arange(8,31)
        taper=.5-.5*np.cos(2*np.pi*idx/999.)
        w=taper[:,None]*np.exp(-2j*np.pi*idx[:,None]*bins/1000)
        x=eeg[lat[:,None]-1001+idx,:]@proj
        amp=np.abs((x-x.mean(1,keepdims=True)).transpose(0,2,1)@w)**2
        calc=np.stack([amp[:,:,(bins>=lo)&(bins<=hi)].sum(2) for lo,hi in [(11,13),(8,30),(18,26)]],axis=-1)
        expected=a['power'][:,0,:6]
        np.testing.assert_allclose(calc,expected,rtol=1e-8,atol=1e-8)
        return np.max(abs(calc-expected)/np.maximum(expected,1e-8))
def get_forenzo(cache,proof,native,counts):
    expected=pd.read_csv(proof)
    sha={Path(r.source).stem:r.sha256 for r in expected.itertuples()}
    assert len(sha)==1125
    for path in sorted(cache.glob('P*/*.npz')):
        rec=json.loads(path.with_suffix('.json').read_text())
        assert digest(path)==rec['cache_sha256']
        h=sha.pop(path.stem)
        assert rec['mat_sha256']==h
        p,v,task,r=re.fullmatch('Subject([0-9]+)_Session([0-9]+)_2D_([A-Z0-9]+)_R([0-9]+)',path.stem).groups()
        with np.load(path) as a:
            raw=native/(path.stem+'.mat')
            if raw.is_file():
                assert digest(raw)==h
                counts['native_verified']+=1
                counts['max_relative_power_difference']=max(counts['max_relative_power_difference'],native_projection(raw,a))
            counts['receipt_verified']+=1
            yield int(p),int(v),task,int(r),a['Y'].tolist(),a['U'].tolist(),a['power'][:,0,:6,0]
    assert not sha

def concordance(y,w,powers,task,collector,person):
    # Compute horizontal and vertical score functions before selecting the role.
    z=np.log(powers)
    for lag in (0,1,-1):
        for i,j in combinations(range(len(y)),2):
            if y[i]!=y[j] or w[i]==w[j]:continue
            a,b=i-lag,j-lag
            if a<0 or b>=len(y) or y[a]!=y[b]:continue
            side=X if y[i] in Y else Y
            if y[a] in side:continue
            dz=z[a]-z[b]
            if side==X:
                mi=dz[1]-dz[0];osa=dz[2]-dz[3]
            else:
                mi=-sum(dz[:2]);osa=-sum(dz[4:6])
            scores=np.sign(np.array([mi,osa])*(w[i]-w[j]))*50
            if (side==X)==(task=='MIOSA2'):scores=scores[::-1]
            collector[lag][person].append([scores[0],scores[0]-scores[1]])
def enumerate_edge(y,u):
    w=[POS[s] if s and ((s in X)!=(q in X)) else 0 for q,s in zip(y,u)]
    result=[]
    for i in range(len(y)-1):
        if (y[i] in X)!=(y[i+1] in X):continue
        products=[w[a]*w[b] for a,q in enumerate(y) if q==y[i]
                  for b,r in enumerate(y) if r==y[i+1] and a!=b]
        score=w[i]*w[i+1]
        ref=sum(products)/len(products)
        sign_ref=sum(products)/sum(map(abs,products)) if score else 0.
        same=products.count(1)/len(products)
        result.append(('y' if y[i] in X else 'x',np.array([score-ref,score-sign_ref,abs(score),int(score==1)-same,int(score==1),int(score==-1)])))
    return w,result
def verify(seq,cache,native,dest):
    stats=[];diagnostics={};roles=defaultdict(list)
    info={'native_verified':0,'receipt_verified':0,'max_relative_power_difference':0.}
    splits={i:defaultdict(list) for i in [0,1,-1]}
    val=pd.read_csv(dest/'S12/estimates.csv').set_index(['scope','metric'])
    supp=pd.read_csv(dest/'S12/support.csv').set_index('scope')
    def estimate(table,key,x):
        a=np.asarray(x)
        r=table.loc[key]
        assert len(a)==int(r.n)
        stats.append(abs(float(a.mean()-r.estimate)))
        pr=2*t.sf(abs(a.mean())*np.sqrt(len(a))/a.std(ddof=1),len(a)-1)
        stats.append(abs(float(pr-r.p)))
        rng=np.random.default_rng(12202026)
        bmean=a[rng.integers(len(a),size=(20000,len(a)))].mean(axis=1)
        stats.extend(abs(np.percentile(bmean,[2.5,97.5])-[r.lo,r.hi]).tolist())
    for tag,runs in [('Stieger_early',get_stieger(seq/'StiegerEvents-V1-4.zip')),
                     ('Stieger_later',get_stieger(seq/'StiegerEvents-Later.zip')),
                     ('Forenzo',get_forenzo(cache,dest/'S12/source.csv',native,info))]:
        people=defaultdict(list);n=0;total=0
        for p,v,k,r,y,u,pw in runs:
            assert len(y)==len(u)
            w,es=enumerate_edge(y,u)
            n+=1;total+=len(y)
            swap=k in ('MIOSA1','MIOSA2') and (p,v) not in ((20,3),(9,2))
            if swap:concordance(y,w,pw,k,splits,p)
            for axis,row in es:
                people[p].append(row)
                if swap:roles[p,k[-1],axis].append(row)
        vals=np.array([np.mean(people[k],axis=0) for k in sorted(people)])*100
        for j,label in [(0,'K'),(1,'K_fixed'),(3,'same_excess'),(4,'same_raw'),(5,'opposite_raw')]:
            estimate(val,(tag,label),vals[:,j])
        allpairs=np.vstack(list(people.values()))
        rr=supp.loc[tag]
        assert len(allpairs)==rr.edges
        assert np.array_equal(allpairs.sum(0)[[2,4,5]],[rr.both_off,rr.same,rr.opposite])
        diagnostics[tag]=dict(people=len(people),runs=n,trials=total,pairs=len(allpairs))
    contrast=pd.read_csv(dest/'S13/decomposition.csv').set_index(['axis','metric'])
    m=np.zeros((25,2,3))
    for p in range(1,26):
        for a,(first,second) in enumerate([('1','2'),('2','1')]):
            m[p-1,a]=.5*(np.mean(roles[p,first,'x'],axis=0)+np.mean(roles[p,second,'y'],axis=0))[:3]
    delta=m[:,0]-m[:,1]
    estimate(val,('Forenzo/MI_minus_OSA_role','K'),100*delta[:,0])
    for label,x in [('delta_K',delta[:,0]),('delta_fixed',delta[:,1]),('delta_q_pct',delta[:,2]),('delta_e',m[:,0,1]/m[:,0,2]-m[:,1,1]/m[:,1,2])]:
        estimate(contrast,('both',label),100*x)
    signals=pd.read_csv(dest/'S14/estimates.csv').set_index(['scope','metric'])
    counts={}
    for lag,scope in [(0,'current'),(1,'prior'),(-1,'following')]:
        a=np.array([np.mean(p,axis=0) for i,p in sorted(splits[lag].items())])
        for j,label in enumerate(['above_half','advantage']):
            estimate(signals,(scope,label),a[:,j])
        counts[scope]=sum(map(len,splits[lag].values()))
        assert counts[scope]==signals.loc[(scope,'advantage'),'comparisons']
    assert max(stats)<1e-10
    audit=dict(recalculated=diagnostics,Forenzo=info,comparisons=counts,scalars_compared=len(stats),max_difference=max(stats),
        scope='Stieger native fields and Forenzo derived files. Enumerated donor pairs, primary point estimates, person intervals and t probabilities including role, exposure and concordance contrasts. Did not independently reproduce Monte Carlo shuffle draws. HDF5 time-domain projection is a subset check.')
    print(audit)
    (dest/'S14/independent.json').write_text(json.dumps(audit,indent=2)+'\n')
if __name__=='__main__':verify(*map(Path,sys.argv[1:5]))
