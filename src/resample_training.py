"""Bootstrap S10 over identities, refitting the global slope without any copies of the test identity."""
from drift import *
def scores_at(coefs,x,old,i,j):
    # Each comparison changes only at (X_pos-X_neg)/(old_pos-old_neg).
    # Ties at the original precision are counted as half.
    a=x[i]-x[j];b=old[i]-old[j]
    z=np.sign(a[b==0]).sum()+np.zeros(len(coefs))
    for direction in [-1,1]:
        m=direction*b>0
        cut=np.sort(a[m]/b[m])
        z+=direction*(len(cut)-np.searchsorted(cut,coefs,side='left')-np.searchsorted(cut,coefs,side='right'))
    return 50*(z-np.sign(a).sum())/len(a)

def boot(trainrow,test):
    ids=np.arange(62);draw=np.random.default_rng(12202026).integers(0,62,(20000,62))
    counts=np.stack([(draw==i).sum(1) for i in ids],axis=1)
    w=trainrow[['num','den']].to_numpy()
    wtot=counts@w
    i,j=pairs(test)
    estimates=np.zeros(len(counts));base=[]
    x=test.X.values;old=test.local.values
    for k in ids:
        a,b=(wtot-counts[:,[k]]*w[k]).T
        assert (b>0).all()
        mask=test.person.values[i]==k+1
        ii,jj=i[mask],j[mask]
        delta=scores_at(a/b,x,old,ii,jj)
        estimates+=counts[:,k]*delta/62
        p,q=w.sum(0)-w[k]
        truth=50*np.mean(np.sign((x[ii]-p/q*old[ii])-(x[jj]-p/q*old[jj]))-np.sign(x[ii]-x[jj]))
        assert abs(truth-scores_at(np.array([p/q]),x,old,ii,jj)[0])<1e-10
        base.append(truth)
    return dict(mean=np.mean(base),resampled_mean=estimates.mean(),lo=np.percentile(estimates,2.5),hi=np.percentile(estimates,97.5))
if __name__=='__main__':
    d=pd.read_csv(sys.argv[1],float_precision='round_trip')
    result=[]
    for ax,g in d.groupby('axis'):
        h=histories(g.sort_values(R+['slot']).reset_index(drop=True))
        gram=train(h[h.session==5])['local'][1]
        result.append(dict(axis=ax,**boot(gram,h[h.session.isin([6,7])].reset_index(drop=True))))
    print(result)
    pd.DataFrame(result).to_csv('results/S10/bootstrap_refit.csv',index=False)
