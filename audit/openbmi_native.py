"""S566. Independent format checks, paired raw releases and native epoched input."""
import gc, json, re, sys
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
import pyedflib as ed
from scipy.io import loadmat
from matrix_sources import (LEE, STAGE, STORE, META, COMMON, CHECK, source, ident, objects, get, checked)
from matrix_views import available, OB, load, name, save
from first_order import BASE, tab
from typing_packets import digest

NATIVE=BASE/'s566views'
LOG=BASE/'s566checks'


def mkey(p,v):
    return f'sourcedata/session{v}/s{p}/sess{v:02d}_subj{p:02d}_EEG_ERP.mat'


def mapping():
    table = {a['file']:a for a in objects(LEE) if a['file'].endswith('.mat')}
    assert set(table)=={mkey(p,v) for p in range(1,55) for v in range(1,3)}
    return table


def check(row,mat):
    p,v,phase=ident(row)
    key=name(OB,p,v,phase)
    f=STAGE/LEE/row['file']
    assert 'sha256:'+checked(f,row)==row['identity']
    t0=load('onset',key)['t']
    y0=load('role',key)['y']
    var='EEG_ERP_'+phase
    a=loadmat(mat,variable_names=[var],simplify_cells=True)[var]
    assert str(a['fs'])=='1000'
    assert np.array_equal(a['ival'], np.arange(1,801))
    assert a['class'].tolist()==[['1','target'],['2','nontarget']]
    assert a['smt'].shape==(800,len(t0),62)
    t=a['t'].astype(int)
    y=a['y_dec']==1
    assert np.array_equal(y,a['y_logic'][0].astype(bool))
    assert np.array_equal(y,a['y_class']=='target')
    assert np.array_equal(~y,a['y_class']=='nontarget')
    ix=np.argsort(t,kind='stable')
    dt=t[ix]-t0
    assert np.array_equal(y[ix],y0) and np.all(dt==0)
    i=np.arange(len(t)).reshape(-1,60)
    early=i.copy();early[:,:2]=i[:,[1,0]]
    expect=np.all(ix.reshape(-1,60)==early,axis=1)
    q=t[:,None]+np.arange(800)
    assert q.max()<len(a['x']) and q.min()>=0
    residual=[];lsb=[];outside=[];errors=[];origin=[]
    source_epoch=None
    with ed.EdfReader(str(f)) as doc:
        np.testing.assert_array_equal(a['chan'],doc.getSignalLabels()[:62])
        k=doc.getNSamples()[0]
        tt,_,desc=doc.readAnnotations()
        np.testing.assert_allclose(tt*1000,t[ix],rtol=0,atol=1.e-5)
        np.testing.assert_array_equal(desc=='Target',y[ix])
        for ch in COMMON:
            j=int(np.flatnonzero(a['chan']==ch).item())
            src=a['x'][:,j]
            smt=np.ascontiguousarray(a['smt'][:,:,j].T)
            if ch=='Pz':source_epoch=smt
            difference=src[q]-smt
            residual.append(np.ptp(difference,axis=1).max())
            errors.append(int(np.sum(np.ptp(difference,axis=1)>1.e-8)))
            origin.append(np.nanmax(np.abs(difference)))
            dest=doc.readSignal(j)
            step=(doc.getPhysicalMaximum(j)-doc.getPhysicalMinimum(j))/(doc.getDigitalMaximum(j)-doc.getDigitalMinimum(j))
            diff=np.abs(dest-src[:k])/step
            lsb.append(float(diff.max()))
            outside.append(int(np.sum(diff>1.)))
    if not np.isfinite(source_epoch).all():raise ValueError('missing samples')
    data=NATIVE/'wave'/key
    save(data,pz=source_epoch)
    with np.load(data) as z:np.testing.assert_array_equal(z['pz'],source_epoch)
    save(NATIVE/'mapping'/key,t=t,source=ix,source_order=y)
    rec=dict(person=p,visit=v,phase=phase,events=len(y),positive=y.sum(),target_mat=1,target_export=2,
        blocks=len(expect),first_swap=expect.sum(),moved=np.sum(ix!=np.arange(len(t))),
        unsorted_role_disagreement=np.sum(y!=y0),after_sort=np.sum(y[ix]!=y0),time_error=np.abs(dt).max(),
        channels=len(COMMON),source_samples=k*len(COMMON),omitted_tail=len(a['x'])-k,
        max_quantization=max(lsb),over_one_lsb=sum(outside),max_offset=max(origin),max_residual=max(residual),
        epoch_channels_over_1e_minus8=sum(errors),pz_bytes=source_epoch.nbytes,epoch_values=source_epoch.size*len(COMMON),
        unique_input=sha256(source_epoch.tobytes()).hexdigest())
    LOG.mkdir(exist_ok=True)
    (LOG/(key+'.json')).write_text(json.dumps(rec,sort_keys=True,default=int))
    print('cross',p,v,phase,len(t),int(expect.sum()),int(np.sum(y!=y0)),max(residual),max(lsb),sum(outside),flush=True)


def prepare(p,v):
    row=mapping()[mkey(p,v)]
    ledger=LOG/f'mat-{p:02d}-{v}.json'
    res=get(row)
    LOG.mkdir(exist_ok=True)
    ledger.write_text(json.dumps(res,sort_keys=True))
    mat=STAGE/LEE/row['file']
    for r in source(LEE):
        if ident(r)[:2]!=(p,v):continue
        check(r,mat)
        gc.collect()


def finish():
    data=pd.DataFrame([json.loads((LOG/(name(OB,*j)+'.json')).read_text())for j in available(OB)])
    table=[json.loads(f.read_bytes())for f in sorted(LOG.glob('mat-*.json'))]
    assert len(table)==len(set(r['sha256'] for r in table))==108
    assert data.unique_input.nunique()==len(data)
    records=[]
    for (pilot,h),g in data.groupby([data.person.eq(1),'phase']):
        out=dict(pilot=pilot,phase=h,people=g.person.nunique(),files=len(g))
        for k in ['events','positive','blocks','first_swap','moved','unsorted_role_disagreement','after_sort',
                  'source_samples','omitted_tail','over_one_lsb','epoch_channels_over_1e_minus8','epoch_values']:
            out[k]=g[k].sum()
        for k in ['max_quantization','max_residual','time_error']:
            out[k]=g[k].max()
        records.append(out)
    tab(566,'mapping',records)
    tab(566,'sources',[dict(originals=len(table),source_bytes=sum(x['bytes'] for x in table),
        source_list=sha256(''.join(r['sha256']for r in table).encode()).hexdigest())])
    tab(566,'seal',[dict(tag=k,**digest(list((NATIVE/k).glob('*.npz'))))for k in ['wave','mapping']])
    print(pd.DataFrame(records).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='seal':finish()
    else:prepare(int(sys.argv[1]),int(sys.argv[2]))
