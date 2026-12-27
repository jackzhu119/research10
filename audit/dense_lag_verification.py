"""Independent checks of the prespecified external signal inputs and exceptional pairs."""
import numpy as np
from speller_download import FS,NEW,streams
from whole_run_views import DEST,blind
from epoch_reassembly import overlaps
from bin_control import fixed_map,baseline
from first_order import tab


def run():
    rows=[]
    for g in NEW:
        a=streams(g)
        # A deterministic sample from every release and every residual edge.
        check=set(np.linspace(0,len(a)-1,5).astype(int))
        tested=0;residual=0;digital_flat=0;worst=0;identical=0
        for j,s in enumerate(a):
            with np.load(DEST/g/(s+'.npz'))as d:
                extra=d['permuted'];ix=d['ix']
                if j not in check and not len(extra):continue
                base=d['recorded'];u=d['ticks']
            X,sites,t,_=blind(g,s)
            np.testing.assert_array_equal(u,t[ix])
            x,q,p,inv=fixed_map(FS[g])
            A=X[u[:,None]+np.arange(x[0],x[-1]),sites.index('Pz')]
            v=baseline(A[:,p],q[4])
            for i,l,k in extra:
                residual+=1
                r=A[i,p[k:]];b=A[l,p[:-k]]
                digital_flat+=int(np.ptp(r)==0 and np.ptp(b)==0)
                identical+=int(np.array_equal(r,b))
                e=abs(np.diff(v[i].astype(float))[k:]-np.diff(v[l].astype(float))[:-k])
                tol=8*np.finfo(np.float32).eps*np.max(abs(v))
                worst=max(worst,e.max()/tol)
                assert e.max()<=tol and u[l]-u[i]==k
            def dense(E,n,h):
                out=np.zeros((n,n),int)
                out[E[:,0],E[:,1]]=E[:,2]
                return out
            # S379 dense algorithm on each deterministic 12-event segment.
            for first in range(0,len(u),12):
                cut=slice(first,first+12)
                n=min(12,len(u)-first)
                if n<2:continue
                for h,S in [(baseline(A[cut],q[4]),base),(v[cut],extra)]:
                    sel=S[((S[:,:2]>=first)&(S[:,:2]<first+n)).all(1)].copy()
                    sel[:,:2]-=first
                    np.testing.assert_array_equal(overlaps(h),dense(sel,n,len(h[0])))
                    tested+=1
        rows.append(dict(dataset=g,subsets_checked=tested,max_scaled_residual=worst,
               remaining=residual,unchanged_flat=digital_flat,identical_raw=identical))
    tab(484,'validation',rows)
    print(rows)


if __name__=='__main__':run()
