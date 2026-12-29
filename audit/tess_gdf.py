"""S608. Independent native-GDF parser, file clocks and event-convention audit."""
import io,struct,re,hashlib,json,sys,zipfile
from pathlib import Path
from collections import Counter
from datetime import datetime,timedelta,timezone
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from rest_sources import CHANNELS,SEVEN,signals,baseline,covs
from tess_zip import Parts,BASE,ROOT,tab
from rotation_decomposition import save

CHECK=BASE/'s608check'
VIEWS=BASE/'s608data'
FS=512
CENTRAL=ZoneInfo('America/Chicago')
def digest(v):return hashlib.sha256(v).hexdigest()


def identity(d,j,q):
    m=re.search(r's(\d+)_r(\d+)_(\d{4}_\d\d_\d\d_\d{6})\.gdf$',q)
    s,r,t=m.groups()
    outer,inner,file_id=[int(v) for v in re.findall(r'Subject_(-?\d+)',q)]
    # Same person across visits as indicated by the outer directories. Do not
    # match offline crossover negative IDs to online IDs by performance.
    uid=int(q.split('/')[1][-1])+800 if d==4 else outer
    when=datetime.strptime(t,'%Y_%m_%d_%H%M%S')
    kind='quiet'if 'stimulation' in q.lower()else 'offline'if 'offline'in q.lower()else 'online'
    return dict(code=f'd{d}-{j:04d}',d=d,j=j,person=uid,kind=kind,session=int(s),run=int(r),
                day=int(when.strftime('%Y%m%d')),clock=int(when.replace(tzinfo=CENTRAL).timestamp()),
                nominal_id=inner,outer_id=outer,file_id=file_id,label_conflict=int(len({outer,inner,file_id})>1))


def gdf(b):
    assert b[:8].startswith(b'GDF 2.')
    H=struct.unpack_from('<H',b,184)[0]*256
    n,a,dt,k=struct.unpack_from('<qIIH',b,236)
    assert a==dt==1 and 0<n<7200 and H>=(k+1)*256
    names=[b[256+16*i:272+16*i].decode('latin1').strip(' \x00').upper()for i in range(k)]
    def field(loc,t):return np.frombuffer(b,offset=256+k*loc,dtype=t,count=k)
    assert np.all(field(216,'<i4')==512) and np.all(field(220,'<i4')==16)
    assert np.array_equal(field(104,'<f8'),field(120,'<f8'))and np.array_equal(field(112,'<f8'),field(128,'<f8'))
    z=H+4*FS*n*k
    x=np.frombuffer(b,offset=H,dtype='<f4',count=n*k*FS).reshape(n,k,FS)
    stamp=struct.unpack_from('<Q',b,168)[0]/2**32
    clock=(stamp-(datetime(1970,1,1).toordinal()+366))*86400
    if len(b)>z:
        mode=b[z];count=int.from_bytes(b[z+1:z+4],'little')
        hz=struct.unpack_from('<f',b,z+4)[0]
        assert mode in (1,3) and hz==512 and len(b)-z==8+count*(6 if mode==1 else 12)
        tick=np.frombuffer(b,offset=z+8,dtype='<u4',count=count).astype(int)-1
        typ=np.frombuffer(b,offset=z+8+4*count,dtype='<u2',count=count).astype(int)
    else:
        tick=typ=np.empty(0,int)
    meta=dict(gdf_time=clock,seconds=n,n_channels=k,sha256=digest(b),payload=digest(memoryview(b)[H:z]),
              names=' '.join(names),events=len(tick),ordered=int(np.all(np.diff(tick)>=0)),
              codes=','.join(f'{int(a)}:{n}'for a,n in sorted(Counter(typ).items())))
    return meta,x,names,tick,typ


def get_channels(names):
    # CPz is the hardware common reference per SI 89-93, not an estimate.
    if all(c in names or c=='CPZ' for c in CHANNELS):return CHANNELS
    if all(c in names for c in SEVEN):return SEVEN
    return []


def physical(x,names,keep):
    if not keep:raise ValueError('Inadequate montage')
    if not all(names.count(z)==1 or (z=='CPZ' and z not in names)for z in keep):raise ValueError('Ambiguous lead')
    return np.stack([x[:,names.index(z)].reshape(-1) if z in names else np.zeros(len(x)*FS,dtype=x.dtype)
                     for z in keep])


def log_fields(blob):
    out={}
    for line in blob.decode('latin1').splitlines():
        tok=line.strip().split()
        if len(tok)==2 and re.fullmatch(r'[a-zA-Z0-9_]+',tok[0]):
            try:out[tok[0].lower()]=float(tok[1])
            except ValueError:pass
    return out


def audit_trace(t,code,p,log):
    # Neither signal values nor predictions enter the timing/label audit.
    m=dict(cue=int(np.isin(code,[769,770]).sum()),target=int(np.isin(code,[7691,7701]).sum()),
        left=int((code==769).sum()),right=int((code==770).sum()),trace=int(bool(p)),config=int(bool(log)))
    z=log_fields(log)
    for key in ['cuetime','timeout','resulttime','ntrials','detectionthresholdrh','detectionthresholdlh',
                'lh_threhsold_hits','rh_threhsold_hits','lh_wronghits','rh_wronghits']:
        m[key]=z.get(key,np.nan)
    arm=np.flatnonzero(np.isin(code,[769,770]))
    start=np.flatnonzero(np.isin(code,[7691,7701]))
    stop=np.flatnonzero(np.isin(code,[7692,7693,7694,7702,7703,7704]))
    correct=len(arm)>0 and len(arm)==len(start)==len(stop)
    if correct:
        correct=(np.all(arm<start)and np.all(start<stop)and np.all(stop[:-1]<arm[1:])
                  and np.array_equal(code[arm],code[start]//10)and np.array_equal(code[arm],code[stop]//10))
    m['aligned']=int(correct)
    m['result_events']=len(stop)
    if not correct:return m,None
    y=code[arm]-769
    result=code[stop]%10
    m.update(earliest=int(t[arm].min()),latest=int(t[start].max()),
          cue_dmin=int((t[start]-t[arm]).min()),cue_dmax=int((t[start]-t[arm]).max()),
          duration_min=int((t[stop]-t[start]).min()),duration_max=int((t[stop]-t[start]).max()),
          short=int((t[stop]-t[start]<FS).sum()),recorded_end=int(t[stop].max()))
    for side,l in enumerate(['lh','rh']):
        # GDF xx2 counts all nonhits on d3, not just timeouts.
        # Miss vs timeout requires the setting and terminal probability.
        for state,terminal in [('end2',2),('hit',3),('end4',4)]:
            m[f'{l}_{state}']=int(((y==side)&(result==terminal)).sum())
    if p:
        try:
            parts=p.decode('latin1').splitlines()
            names=parts[0].split()
            a=np.loadtxt(io.StringIO('\n'.join(parts[1:])))
            idx=np.flatnonzero((a[:,0]>=7000)&(a[:,0]==a[:,1])&(a[:,1]==a[:,2]))
            m['trace_header']=int(names==['time','LH','RH'])
            m['trace_markers']=int(np.array_equal(a[idx,0],np.stack([code[start],code[stop]],1).ravel()))
            if m['trace_markers']:
                terminal=a[idx[1::2]-1,:]
                outcome=np.where(result==2,-1,np.where(result==3,y,1-y))
                m['traced_non_timeout']=int((outcome!=-1).sum())
                m['traced_same']=int(((terminal[:,1:].argmax(1)==outcome)&(outcome!=-1)).sum())
                m['trace_dt']=float(abs((t[stop]-t[start])/FS-terminal[:,0]).max())
                m['traced_total_err']=float(abs(terminal[:,1:].sum(1)-100).max())
        except (ValueError,IndexError):m['trace_markers']=0
    return m,dict(y=y.astype('i1'),result=result.astype('i1'),cue=t[arm],execution=t[start],end=t[stop])


def get_log(z,loc,entry,suff):
    key=entry.filename[:-4]+suff
    return z.read(key)if key in loc else b''


def audit(d):
    rows=[]
    loc=CHECK/f'd{d}'
    loc.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(Parts(d))as z:
        members=set(z.namelist())
        for j,e in enumerate(z.infolist()):
            if not e.filename.endswith('.gdf'):continue
            m=identity(d,j,e.filename)
            b=z.read(e)
            try:r,x,names,t,c=gdf(b)
            except Exception as exc:
                print('record',j,type(exc).__name__,flush=True);raise
            r['clock_delta']=round(r['gdf_time']-m['clock'],5)
            r['sites']=len(get_channels(names))
            r['cpz_self_difference']=int('CPZ'not in names and r['sites']==14)
            if m['kind']=='online':
                inf,a=audit_trace(t,c,get_log(z,members,e,'_probabilities_log.txt'),get_log(z,members,e,'.log'))
                r.update(inf)
                if a is not None:save(loc/(m['code']+'.npz'),**a)
            elif m['kind']=='quiet':
                targets=[55555,10,50,51,52,11,55555]
                r['timeline']=' '.join(f'{x}:{u}'for x,u in zip(c,t))
                r['complete']=int(c.tolist()==targets)
                if r['complete']:
                    r['first_len']=int(t[2]-t[1]);r['last_len']=int(t[6]-t[5]);r['condition_len']=int(t[4]-t[3])
            m.update(r)
            rows.append(m)
            del b,x
    w=pd.DataFrame(rows)
    w.to_csv(CHECK/f'audit{d}.csv',index=False)
    print('sources',d,len(w),'same_payload',w.payload.duplicated().sum())
    print(w.groupby(['kind','sites','n_channels']).size().to_string())
    print('clock',w.clock_delta.min(),w.clock_delta.max(),'conflicts',w.label_conflict.sum())
    o=w[w.kind=='online']
    a=o[o.aligned==1]
    print('online, aligned, traced',len(o),len(a),int(a.trace_markers.sum()),'short',a.short.sum())
    print('trace agreement',a.traced_same.sum(),a.traced_non_timeout.sum())
    print('codes on gaps',o[o.aligned!=1].codes.value_counts().head(4).to_string()[:360])
    if (w.kind=='quiet').any():print(w[w.kind=='quiet'].codes.value_counts().head(5).to_string())


if __name__=='__main__':
    for d in sys.argv[1:]:audit(int(d))
