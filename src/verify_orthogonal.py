"""Independent 2D verification using raw MAT numeric cell traversal and exact ordered donor products."""
import sys,json,hashlib
from pathlib import Path
from zipfile import ZipFile
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import t as student
from s8_independent import as_mat,cell_vectors,frames,adjust

def read(key):
    v,i=key
    name=f'S{i}_Session_{v}'
    p=Path('output')/('S8Source' if v==5 else 'S10Source')/(name+'-Clock-and-Cursor.zip')
    with ZipFile(p) as z,ZipFile('output/StiegerEvents/StiegerEvents-Later.zip') as events:
        m=json.loads(z.read('Provenance.json'))
        a=events.read(name+'.mat.TrialData')
        assert hashlib.sha256(a).hexdigest()==m['native_trialdata_sha256']
        out=[]
        for j,(row,clock,x,y) in enumerate(zip(as_mat(a),*(cell_vectors(z.read(k+'.miMATRIX')) for k in ['time','positionx','positiony']),strict=True)):
            if row.tasknumber!=3:continue
            u=0 if np.isnan(row.targethitnumber) else int(row.targethitnumber)
            pair=[next(2*val-1 for h,val,ms,cap in frames(clock,zv,row.resultind) if h=='1000') for zv in [x,y]]
            out.append((v,i,j,int(row.runnumber),int(row.targetnumber),u,*pair))
    return out

def run_calc(y,u,x,axis):
    codes=(1,2) if axis=='x' else (3,4)
    w=np.array([0 if k not in codes else 1 if k==codes[0] else -1 for k in u])
    eligible=[i for i in range(len(y)) if y[i] not in codes and np.isfinite(x[i])]
    vals=[]
    for i in eligible:
        if i+1 not in eligible:continue
        a=[l for l in eligible if y[l]==y[i]]
        b=[r for r in eligible if y[r]==y[i+1]]
        ref=np.mean([(x[l]*x[r],x[l]*w[r]) for l,r in product(a,b) if l!=r],axis=0)
        vals.append(100*(np.array([x[i]*x[i+1],x[i]*w[i+1]])-ref))
    return vals

def main(root,cache,late=False):
    visits=range(8,12) if late else [5,6,7]
    people=(sorted(int(f.name.split('_')[0][1:]) for f in Path('output/S10Source').glob('S*_Session_8-Clock-and-Cursor.zip')) if late else list(range(1,63)))
    assert len(people)==(41 if late else 62)
    with ProcessPoolExecutor(max_workers=3) as pool:
        d=pd.DataFrame([r for a in pool.map(read,product(visits,people)) for r in a],
            columns=['session','person','native_index','run','Y','U','x','y'])
    saved=pd.read_csv(cache,float_precision='round_trip')[d.columns].sort_values(['session','person','native_index'])
    np.testing.assert_allclose(d,saved,atol=0,rtol=0,equal_nan=True)
    assert len(d)==len(people)*len(visits)*150
    obs=pd.read_csv(root/'estimates.csv')
    obs=obs[obs.primary]
    audit=dict(native=len(d),source_max_error=0,edge_counts={},missing=d[['x','y']].isna().sum().to_dict())
    values=[]
    for axis in ['x','y']:
        groups=defaultdict(list)
        for (i,v,r),s in d.groupby(['person','session','run']):
            groups[i].extend(run_calc(s.Y.values,s.U.values,s[axis].values,axis))
        audit['edge_counts'][axis]=sum(map(len,groups.values()))
        for col in [0,1]:
            values.append(np.array([np.mean(groups[i],axis=0)[col] for i in people]))
    stat=np.array([x.mean() for x in values])
    p=np.array([2*student.sf(abs(x.mean())/x.std(ddof=1)*np.sqrt(len(x)),len(x)-1) for x in values])
    emax=max(abs(stat-obs.estimate).max(),abs(p-obs.p).max(),abs(np.array(adjust(p.tolist()))-obs.holm).max())
    assert emax<1e-10
    audit.update(estimate_and_test_max_error=emax,scope='all late 1 s values, primary means and Holm tests' if late else 'all S11 native 1 s values, primary means and Holm tests')
    (root/'independent.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),late=(sys.argv[3:]==['late']))
