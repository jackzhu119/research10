"""S20. End-relative associations. No unverified Forenzo cue clock."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import json,hashlib,sys
from stats_common import describe,holm
from history_discordance import read
EDGE='earlier_edge_fixed_command'
CMD='earlier_command_fixed_edge'
def end_pairs(y,u):
    # Each index i names the completed trial. Current target is i+1.
    i,j=np.triu_indices(len(y)-1,1)
    keep=(y[i+1]==y[j+1])&(u[i]!=0)&(u[j]!=0)
    i,j=i[keep],j[keep]
    for key,ok,v in [(EDGE,y[i]==y[j],u),(CMD,u[i]==u[j],y),
                       ('earlier_edge',np.ones(len(i),bool),u),
                       ('earlier_command',np.ones(len(i),bool),y),
                       ('correct_command',(u[i]==y[i])&(u[j]==y[j]),y),
                       ('miss_command',(u[i]!=y[i])&(u[j]!=y[j]),y)]:
        m=ok&(v[i]!=v[j])
        if m.any():yield key,i[m],j[m],np.sign(v[i[m]]-v[j[m]])
def sides(a):
    return np.where(a==0,0,np.where(a%2==1,1,-1))
def reference(base,res):
    # Compare preceding pre-cue EEG to the same trial's post-result signal.
    collection=[];tab=pd.read_csv(res/'estimates.csv').set_index(['axis','lag','metric','phase'])
    for p,v,k,noisy,q,a,b in read(base,{7}):
        assert b['within_equal']==b['within']
        for r in np.unique(k[:,2]):
            mask=k[:,2]==r
            g=k[mask];dim=g[0,1]
            if dim==3:continue
            assert np.all(g[:,1]==dim)
            z=q[mask,:,1]-q[mask,:,0] if dim==1 else -q[mask,:,:2].sum(2)
            e=np.c_[z[:,1],np.roll(z[:,0],-1),np.roll(z[:,1],-1)]
            for name,i,j,sign in end_pairs(sides(g[:,4]),sides(g[:,5])):
                d=50*np.sign((e[i]-e[j])*sign[:,None])
                assert np.isfinite(d).all()
                collection.append((p,'x' if dim==1 else 'y',name,len(i),*d.sum(0)))
    d=pd.DataFrame(collection,columns=['person','axis','metric','n','previous_pre','early','late'])
    rows=[];err=[]
    for (axis,name),g in d.groupby(['axis','metric']):
        a=g.groupby('person')[['n','previous_pre','early','late']].sum()
        x=a.iloc[:,1:].div(a.n,axis=0)
        x['early_minus_previous_pre']=x.early-x.previous_pre
        x['late_minus_previous_pre']=x.late-x.previous_pre
        for col in x:rows.append(dict(axis=axis,metric=name,readout=col,pairs=int(a.n.sum()),**describe(x[col])))
        code={EDGE:'attained_given_requested',CMD:'requested_given_attained',
              'correct_command':'requested_after_correct','miss_command':'requested_after_miss','earlier_edge':'attained'}.get(name)
        if code:
            for field,stage in [('early','shared'),('late','unique')]:
                r=tab.loc[(axis,1,code,stage)]
                assert int(r.pairs)==a.n.sum()
                err.append(abs(r.estimate-x[field].mean()))
    assert max(err)<1e-10
    pd.DataFrame(rows).to_csv(res/'preexisting.csv',index=False)
    print('re-indexing comparisons',len(err),'max error',max(err))

def assemble(folder,dest):
    log=pd.read_csv(dest/'source.csv')
    assert len(log)==900 and not log.mismatch.any() and not log.run_diff.any()
    allnames={Path(r.name).stem:r.sha256 for r in log.itertuples()}
    data=[]
    for path in sorted(folder.glob('P*/*.npz')):
        rec=json.loads(path.with_suffix('.json').read_bytes())
        assert rec['sha256']==allnames.pop(path.stem)
        assert rec['cache_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as a:
            p,v,axis,task,slack=[a[k].item() for k in ['person','session','axis','task','slack']]
            assert slack==(4000 if task=='MI' else 4480)
            assert (np.diff(a['start'])-a['duration'][:-1]==slack).all()
            y=sides(a['target']);u=sides(a['attained'])
            assert np.array_equal(a['result'],np.where(u==0,0,y*u))
            assert a['windows'][:2].tolist()==['first','second']
            z=a['power'][:,:2]
            m,o=(z[:,:,1]-z[:,:,0],z[:,:,2]-z[:,:,3]) if axis=='LR' else (-z[:,:,:2].sum(2),-z[:,:,4:].sum(2))
            f=a['proxy']
            e=np.stack([m,o,f[:,:2,0,2],f[:,:2,1,2],f[:,:2,0,0]],2)
            for key,i,j,order in end_pairs(y,u):
                assert np.isfinite(e[i]).all() and np.isfinite(e[j]).all()
                total=50*np.sign((e[i]-e[j])*order[:,None,None]).sum(0)
                for period,b in zip(['early','late'],total):
                    data.append((p,v,axis,task,period,key,len(i),*b))
    assert not allnames
    return pd.DataFrame(data,columns=['person','session','axis','task','period','metric','pairs','central','posterior','fp_low','f_low','fp_offset'])
def forenzo(folder,dest):
    d=assemble(folder,dest);measures=['central','posterior','fp_low','f_low','fp_offset']
    rows=[];counts=[];cells={}
    for (axis,task,period,metric),h in d.groupby(['axis','task','period','metric']):
        a=h.groupby('person')[['pairs']+measures].sum()
        x=a[measures].div(a.pairs,axis=0)
        if task in ['MI','OSA']:
            main='central' if task=='MI' else 'posterior'
            other='posterior' if task=='MI' else 'central'
            x['assignment']=x[main]-x[other]
        counts.append(dict(axis=axis,task=task,period=period,metric=metric,people=len(x),pairs=a.pairs.sum(),clock=4000 if task=='MI' else 4480))
        for col in x:
            cells[axis,task,period,metric,col]=x[col]
            if len(x)>1:rows.append(dict(axis=axis,task=task,period=period,metric=metric,readout=col,**describe(x[col])))
    pd.DataFrame(rows).to_csv(dest/'contrasts.csv',index=False)
    pd.DataFrame(counts).to_csv(dest/'support.csv',index=False)
    def average(keys):
        z=pd.concat([cells[i] for i in keys],axis=1).dropna()
        assert len(z)>1
        return z.mean(1)
    tests=[]
    for task,col in [('MI','central'),('OSA','posterior')]:
        x=average([(axis,task,'early',EDGE,col) for axis in ['LR','UD']])
        tests.append(dict(test='early_'+task,original_4000=task=='MI',**describe(x)))
    x=average([(axis,t,'early',EDGE,'assignment') for axis,t in product(['LR','UD'],['MI','OSA'])])
    tests.append(dict(test='early_assignment',original_4000=False,**describe(x)))
    x=cells['LR','MI','late',CMD,'central']
    tests.append(dict(test='late_MI_LR',original_4000=True,**describe(x)))
    test=pd.DataFrame(tests);test['holm']=holm(test.p)
    test.to_csv(dest/'tests.csv',index=False)
    print(test[['test','original_4000','n','estimate','lo','hi','positive','holm']].round(6).to_string(index=False))
    transport=[]
    for axis,time,metric in product(['LR','UD'],['early','late'],[EDGE,CMD]):
        a=cells[axis,'MI',time,metric,'assignment']
        b=cells[axis,'OSA',time,metric,'assignment']
        for label,z in [('mean_assignment',(a+b)/2),('MI_minus_OSA_assignment',a-b)]:
            transport.append(dict(axis=axis,period=time,metric=metric,contrast=label,**describe(z.dropna())))
    pd.DataFrame(transport).to_csv(dest/'assignment.csv',index=False)
if __name__=='__main__':
    dest=Path(sys.argv[3])
    reference(Path(sys.argv[1]),dest/'stieger')
    forenzo(Path(sys.argv[2]),dest/'forenzo')
