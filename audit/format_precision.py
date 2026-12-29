"""S593. Trace format precision while keeping original decisions and people.

Use the original source fields for physical units. Test an export model
in which all 32 sensors share the original extrema. Truncation and nearest
integer predictions are checked separately including endpoints.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import numpy as np
import pandas as pd
from format_source import manifest,load,DEST
from dreyer_rest import raw_signal,RAW,CHANNELS,LOG
from rest_mdm import measured,subset,score,FULL,MOTOR
from rest_sources import legacy,BASE,ROOT,tab,Q,digest,signals,covs
from rest_blind import heads,OUT


def edf(f,n):
    b=f.read_bytes()
    m=int(b[252:256]);head=int(b[184:192]);r=int(b[236:244])
    assert m==33 and head==256*(1+m)and float(b[244:252])==1.
    def field(off,size=8,dtype=float):
        return np.array([v.strip().decode('latin-1')for v in np.frombuffer(
              b,offset=256+off*m,dtype='S'+str(size),count=m)],dtype)
    names=list(np.char.upper(field(0,16,str)[:-1]))
    assert field(0,16,str)[-1]=='EDF Annotations'
    assert set(field(96,8,str)[:-1])=={'uV'}
    lo,hi=field(104)[:-1],field(112)[:-1]
    bottom,top=field(120)[:-1],field(128)[:-1]
    assert np.ptp(lo)==np.ptp(hi)==0 and np.all(bottom==-32767)and np.all(top==32767)
    count=field(216,dtype=int)
    assert np.all(count[:-1]==512)and len(b)==head+r*2*sum(count)
    x=np.frombuffer(b,dtype='<i2',offset=head).reshape(r,-1)[:,:32*512]
    digital=x.reshape(r,32,512).transpose(1,0,2).reshape(32,-1)
    assert 0<=digital.shape[1]-n<512
    return names,digital[:,:n],lo[0],hi[0]


def raw32(g):
    raw=g.read_bytes();h=int.from_bytes(raw[184:192],'little')
    n=int.from_bytes(raw[236:244],'little')
    assert h==256*33
    names=[v.strip(b'\0 ').decode('latin-1').upper()
         for v in np.frombuffer(raw,offset=256,dtype='S16',count=32)]
    return names,np.frombuffer(raw,offset=h,dtype='<f8',count=n*32).reshape(n,32).T


def one(z):
    load(z)
    f=DEST/z['path'];p=int(f.name[4:6]);r=int(f.name.split('task-R')[1][0])
    g,=(RAW/f'D{p}').glob(f'*R{r}*.gdf')
    b=pd.read_csv(LOG/f'D{p}.csv')
    assert b[b.run==r].sha.item()==digest(g)
    x,t,y,info=raw_signal(g)
    cue=(y==769)|(y==770);idx=t[cue]
    labels,matrix=raw32(g)
    names,a,lo,hi=edf(f,matrix.shape[1])
    assert labels==names
    select=[names.index(ch)for ch in CHANNELS]
    np.testing.assert_allclose(matrix[select],x,atol=1.e-8)
    u=matrix.min();v=matrix.max()
    code=(matrix-u)*65534./(v-u)-32767
    mismatch=np.trunc(code)!=a
    boundary=abs(code-np.rint(code))<=1.e-6
    large=np.sum(abs(code-a)>1.000001)
    step=(hi-lo)/65534
    # Select only EEG features; no other lead enters the classifier here.
    xd=lo+(a[select].astype(float)+32767)*step
    def legacy_input(e):
        chunks=e[:,idx[:,None]+np.arange(-1536,512)].transpose(1,0,2)
        return covs(signals(chunks,512)[0][:,:,-512:])
    with ZipFile(legacy(1716))as file:
        with np.load(BytesIO(file.read('cache/Dreyer/D'+str(p)+'.npz')))as src:
            keep=src['run']==r
            np.testing.assert_array_equal(src['source_sample'][keep],idx)
            np.testing.assert_array_equal(src['hand'][keep],y[cue]-769)
            target=Q@src['cov'][keep,0].astype(float)@Q.T
    def errors(e):
        return np.linalg.norm(e-target,axis=(1,2))/np.linalg.norm(target,axis=(1,2))
    gerr=errors(legacy_input(x));eerr=errors(legacy_input(xd))
    np.testing.assert_allclose(gerr.max(),b[b.run==r].max_rel.item(),atol=1.e-9)
    c,d=[covs(signals(vv,512)[0][:,idx[:,None]+np.arange(512)].transpose(1,0,2))
               for vv in (x,xd)]
    details={}
    H=heads()
    key=f'dreyer-{p:02d}'
    with np.load(OUT/(key+'.npz'))as anchor:
        for label in ('full','intact'):
            if label=='intact':
                a7=subset(FULL,MOTOR)
                c=measured(c,a7);d=measured(d,a7)
            def margins(k):
                return score(k,H[label+'_inverse'],H[label+'_scale'])-anchor[label+'_rest'][:,None]
            sa=margins(c);sb=margins(d)
            np.testing.assert_allclose(sa,anchor[label][:,40*(r-1):40*r]-anchor[label+'_rest'][:,None],atol=1.e-9)
            details[label+'_flips']=int(((sa.mean(0)>0)!=(sb.mean(0)>0)).sum())
            details[label+'_mean_abs']=np.mean(abs(sa.mean(0)-sb.mean(0)))
    return dict(p=p,run=r,samples=matrix.shape[1],values=a.size,n=len(idx),
        negative_peak=names[matrix.min(1).argmin()],positive_peak=names[matrix.max(1).argmax()],
        max_uv=v,min_uv=u,step_uv=step,raw_rmse=np.sqrt(np.square(xd-x).mean()),
        nearest_mismatch=np.sum(np.rint(code)!=a),trunc_mismatch=mismatch.sum(),
        unexplained=int((mismatch&~boundary).sum()),over_one=large,raw_max=gerr.max(),
        edf_max=eerr.max(),raw_med=np.median(gerr),edf_med=np.median(eerr),**details)


def run():
    with ProcessPoolExecutor(3)as pool:data=pd.DataFrame(pool.map(one,manifest()))
    out=BASE/'s593check';out.mkdir(exist_ok=True)
    data.to_csv(out/'traces.csv',index=False)
    print(data[['p','run','step_uv','positive_peak','trunc_mismatch','unexplained','raw_max','edf_max','full_flips']].to_string(index=False))
    a=[]
    for name,subset in [('adjacent',data.p!=78),('flagged',data.p==78)]:
        g=data[subset]
        a.append(dict(condition=name,people=g.p.nunique(),runs=len(g),n=g.n.sum(),
            values=g['values'].sum(),p4_max=int((g.positive_peak=='P4').sum()),
            min_step=g.step_uv.min(),max_step=g.step_uv.max(),median_rmse=g.raw_rmse.median(),
            absolute_14=g.full_mean_abs.mean(),absolute_7=g.intact_mean_abs.mean(),
            raw_max=g.raw_max.max(),edf_max=g.edf_max.max(),raw_median=g.raw_med.median(),
            edf_median=g.edf_med.median(),**{c:g[c].sum()for c in ['nearest_mismatch','trunc_mismatch',
            'unexplained','over_one','intact_flips','full_flips']}))
    tab(593,'trace',a)
    print(pd.DataFrame(a).to_string(index=False))


if __name__=='__main__':run()
