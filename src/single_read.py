"""S171. A two-tick sum difference, localized before looking at an EEG trace."""
import numpy as np
from fixed_observation import direct,tracks,free
from solitary import exposed

L=750
K=8
MATCH=[(99,99)]*18
LENGTHS=MATCH.copy()
LENGTHS[K]=(100,98)

def packets(x,lengths):
    if x.shape!=(36,100) or not np.isfinite(x).all():raise ValueError('Need 36 finite packets with 100 ticks')
    return [v[:k] for v,k in zip(x,np.ravel(lengths),strict=True)]

def theta(arrays):
    z=np.concatenate(arrays)
    assert len(z)==2*L
    return np.array([z.mean(),z.std()])

def two_predictions(x,t):
    """Closed read just after zero-based t. No sign or later observations accepted."""
    if not K<=t<=K+6 or len(x)!=2*t+2:raise ValueError('Expected the informative closed prefix')
    old=np.array(x[:2*K]).reshape(K,2,99).transpose(1,0,2).reshape(2,-1)[:,::-1]
    # Older timestamps on the shared age scale. Each alternative adds two ticks.
    p,q=x[2*K:2*K+2]
    R=(t-K)*99
    u=L-R-len(p);v=L-R-len(q)
    assert (u>=0 and v-u==2 and (v-1)//99==u//99 and K-1-u//99==t-7)
    both=[old[0,:u],old[1,:u],p,q]+x[2*K+2:]
    return np.stack([theta(both+[old[1-c,u:v]]) for c in (0,1)])

def literal(x,order):
    addresses=np.column_stack([order,1-order]).ravel()
    return direct(x,addresses,L)[2::2]

def alternatives(x,t,a,b):
    """Two simulated true orders. Return the exact any-difference score in each direction."""
    d,edge,tick=tracks(x,np.stack([a,b]))
    changed=d[0]!=d[1]
    first=int(changed.argmax()+1) if changed.any() else len(x)+1
    return dict(after=t+1,read_pair=t+2,older=t-6,one=int(first==1),prefix=float(np.mean(first<=tick)),
            all_ticks=int(first<=len(x)),contact=int(edge[0]!=edge[1] or tick[0]!=tick[1]),
            first_change=first,left_ticks=int(tick[0]),right_ticks=int(tick[1]),longer=int(max(tick)),
            analog=float(np.max(abs(np.subtract(a,b)))))

def verify(x,rng):
    """Simulate all closed positions twice at matched length, then with one exception."""
    z=rng.integers(2,size=(2,18))
    p=packets(x,MATCH)
    matched=np.stack([literal(p,a) for a in z])
    predicted=free(np.stack(p),L)[2::2]
    np.testing.assert_allclose(matched[0],matched[1],rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(matched[0],predicted,rtol=1e-10,atol=1e-10)
    stimulus=np.array(p[2::2])
    v,_,_=tracks(stimulus,matched)
    w,_,_=tracks(stimulus,predicted)
    assert np.array_equal(v[0],v[1]) and np.array_equal(v[0],w)
    p=packets(x,LENGTHS)
    y=z.copy()
    # Reverse the relevant relative bits under independent reassignment of all others.
    y[1,1:K]=1^y[0,1:K]^y[0,K]^y[1,K]
    simulated=np.stack([literal(p,a) for a in y])
    control=rng.integers(2,size=(2,18))
    for row,orig in zip(control,y,strict=True):
        row[1:K]=orig[1:K]^orig[K]^row[K]
    ref=np.stack([literal(p,a) for a in control])
    np.testing.assert_allclose(simulated,ref,rtol=1e-10,atol=1.e-10)
    records=[];off_target=matched_drift=0
    for t,s in enumerate(p[2::2]):
        states,copy=simulated[:,t],ref[:,t]
        d,e,n=tracks(s,states)
        u,c,l=tracks(s,copy)
        assert np.array_equal(d,u) and np.array_equal(e,c) and np.array_equal(n,l)
        if K<=t<=K+6:
            m=exposed(LENGTHS,K,L,t)
            assert m==1<<(t-7)
            h=two_predictions(p[:2*t+2],t)
            expected=h[y[:,t-7]^y[:,K]]
            np.testing.assert_allclose(states,expected,rtol=1e-10,atol=1e-10)
            assert np.array_equal(d,tracks(s,expected)[0])
            records.append(alternatives(s,t,*h))
        else:
            off_target+=int(not np.array_equal(d[0],d[1]))
            # At t=15 both queues still retain the same count of samples from pair nine.
            # Which physical suffix they use differs from matched even though signs cancel.
            if t<K or (t-K)*99>=L:
                matched_drift+=int(not np.array_equal(d[0,:99],v[0,t]))
    assert not off_target and not matched_drift and len(records)==7
    return records
