"""Independent S9 and S10 route: re-read native bytes, enumerate blocks and rank pairs.
Run in the restored S8 directory with code on PYTHONPATH, passing project root
and private paths.csv as arguments. Never depends on drift.py or reversal.py.
"""
from pathlib import Path
from zipfile import ZipFile
from itertools import product
from collections import defaultdict
import sys,json,hashlib
import pandas as pd
import numpy as np
from scipy.stats import t
from s8_independent import as_mat,cell_vectors,frames,native_sign
from concurrent.futures import ProcessPoolExecutor

def check_source(key):
    v,i=key
    name=f'S{i}_Session_{v}'
    p=Path('output')/('S8Source' if v==5 else 'S10Source')/(name+'-Clock-and-Cursor.zip')
    with ZipFile(p) as z,ZipFile('output/StiegerEvents/StiegerEvents-Later.zip') as events:
        m=json.loads(z.read('Provenance.json'))
        a=events.read(name+'.mat.TrialData')
        assert hashlib.sha256(a).hexdigest()==m['native_trialdata_sha256']
        out=[]
        for j,(row,clock,x,y) in enumerate(zip(as_mat(a),*(cell_vectors(z.read(k+'.miMATRIX')) for k in ['time','positionx','positiony']),strict=True)):
            if row.tasknumber==3:continue
            axis='LR' if row.tasknumber==1 else 'UD'
            u=0 if np.isnan(row.targethitnumber) else native_sign(row.targethitnumber,row.tasknumber)
            target=native_sign(row.targetnumber,row.tasknumber)
            frame={h:(val,cap) for h,val,ms,cap in frames(clock,x if axis=='LR' else y,row.resultind)}
            out.append((v,i,j,axis,int(row.runnumber),target,u,np.sign(frame['40'][0]-.5),frame['1000'][0]*2-1,frame['1000'][1]))
    return out

def independent(root,cache):
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=[r for a in pool.map(check_source,product([5,6,7],range(1,63))) for r in a]
    keys=['session','person','native_index','axis','run','Y','U','40','X','cap1000']
    raw=pd.DataFrame(data,columns=keys)
    saved=pd.read_csv(cache,float_precision='round_trip')[keys].sort_values(keys[:3]).reset_index(drop=True)
    assert raw.equals(saved) or (raw==saved).all().all()
    proof=dict(source_slots=len(raw),max_x_error=float(abs(raw.X-saved.X).max()))
    for axis,a in raw.groupby('axis'):
        gram=np.zeros((62,2));pools=defaultdict(list)
        edges=defaultdict(list);reverse=defaultdict(list)
        for (person,visit,run),s in a.groupby(['person','session','run']):
            y=s.Y.to_numpy();x=s.X.to_numpy();u=s.U.to_numpy()
            assert len(x)==25
            assert np.all(np.diff(s.native_index)==1)
            if visit==5:
                prev=np.r_[0,y[:-1]]
                for j in range(1,len(x)):
                    if y[j]==y[j-1]:continue
                    m=np.flatnonzero((prev==prev[j-1])&(y==y[j-1]))
                    n=np.flatnonzero((prev==prev[j])&(y==y[j]))
                    assert not set(m)&set(n)
                    current=[]
                    for c in [s['40'].values,np.sign(x)]:
                        ref=np.mean([u[l]*c[r]-u[r]*c[l] for l,r in product(m,n)])
                        current.append(100*(u[j-1]*c[j]-u[j]*c[j-1]-ref))
                    reverse[person].append(current)
            group=defaultdict(list)
            for j in range(2,25):group[tuple(y[j-2:j+1])].append(j)
            for k,w in group.items():
                h=(x[np.array(w)-2]+x[np.array(w)-1])/2
                if visit==5:
                    # Sum all distinct pairwise differences divided by the cell size.
                    for i,b in enumerate(w):
                        for l in range(i):
                            d=h[i]-h[l]
                            gram[person-1]+=np.array([d*(x[b]-x[w[l]]),d*d])/len(w)
                elif k[-1]>0:
                    for b,c in product(w,group.get(k[:2]+(-1,),[])):
                        pools[person].append((x[b]-x[c],(x[b-2]+x[b-1])/2,(x[c-2]+x[c-1])/2,x[b],x[c]))
            if visit==5:continue
            buckets=defaultdict(list);pos={}
            for j in range(0,24,2):
                if y[j]==y[j+1]:continue
                pair=x[j:j+2]
                key=(0 if j==0 else y[j-1],y[j],y[j+1])
                pos[j]=(key,np.array([np.mean(pair),np.mean(pair*y[j:j+2])]))
                buckets[key].append(j)
            for j,(k,m) in pos.items():
                if j+2 not in pos:continue
                kk,h=pos[j+2]
                comp=[pos[l][1]*pos[r][1] for l,r in product(buckets[k],buckets[kk]) if l!=r]
                edges[person].append(100*(m*h-np.mean(comp,axis=0)))
        assert len(reverse)==len(pools)==len(edges)==62
        rev=np.array([np.mean(reverse[i],axis=0) for i in range(1,63)])
        s9=pd.read_csv(root/'results/S9/reversal.csv')
        orig=s9[(s9.axis==axis)&(s9.contrast=='asymmetry')].sort_values('h')
        np.testing.assert_allclose(rev.mean(0),orig.estimate,atol=1e-10)
        fx=gram.sum(axis=0)-gram
        betas=fx[:,0]/fx[:,1]
        rank=[];support=0
        for i,coef in enumerate(betas,1):
            diff,l,r,p,q=np.array(pools[i]).T
            support+=len(diff)
            rank.append(50*(np.sign((p-coef*l)-(q-coef*r))-np.sign(diff)).mean())
        ab=np.array([np.mean(edges[i],axis=0) for i in range(1,63)])
        estimates={'M':ab[:,0],'H':ab[:,1],'M_minus_H':ab[:,0]-ab[:,1],'conditional_delta':np.array(rank)}
        observed=pd.read_csv(root/'results/S10/estimates.csv')
        observed=observed[(observed.axis==axis)&(observed.visit=='pooled')].set_index('metric')
        err=[]
        for k,v in estimates.items():
            r=observed.loc[k]
            p=2*t.sf(abs(v.mean()/v.std(ddof=1)*np.sqrt(len(v))),len(v)-1)
            err.extend([abs(v.mean()-r.estimate),abs(p-r.p)])
        assert max(err)<1e-10,err
        proof[axis]=dict(max_error=max(err),rank_comparisons=support,block_edges=sum(map(len,edges.values())),
                       reverse_max_error=max(abs(rev.mean(0)-orig.estimate.values)))
    proof['status']='matched S9 time differences and S10 block and conditional rank means and paired t probabilities'
    print(proof)
    (root/'results/S10/independent.json').write_text(json.dumps(proof,indent=2)+'\n')
if __name__=='__main__':
    independent(Path(sys.argv[1]),Path(sys.argv[2]))
