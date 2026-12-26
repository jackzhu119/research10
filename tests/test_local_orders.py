import unittest
from itertools import product,permutations
from math import prod,log,lcm
from fractions import Fraction as F
import numpy as np
from ordered_groups import static,block_group,online_direct,snell,adaptive_snell,ray_min,product_score,cyclic,subgroup,mean
from assignment_evidence import categorical as global_monitor
from local_orders import monitor,categorical,poly,bags
from kinematic_evidence import smaller_groups

def testlaw(m,weights,R):
    inc=tuple(j for j,n in enumerate(m)for _ in range(n))
    terms={a:prod(int(row[j])for row,j in zip(weights,a))for a in set(permutations(inc))}
    f=product_score(terms)
    obs=[tuple(map(int,r))for r in R.T]
    return f,obs,{v:f(v)for v in product(obs,repeat=sum(m))}

class Groups(unittest.TestCase):
    def test_feedback(self):
        a,b=0,1
        p={(a,b,a,a):3,(b,a,a,a):1,(a,b,b,b):1,(b,a,b,b):3}
        u=online_direct(p,(2,2))
        self.assertEqual(set(u.values()),{1})
        t=dict(u)
        for x,r in p.items():t[x]=F(r,2)
        self.assertEqual(adaptive_snell((2,2),p,t),F(3,2))
        self.assertEqual(adaptive_snell((2,2),p,u),1)

    def test_coloring(self):
        swap=((0,1,2,3),(1,0,3,2))
        v=(1,1);w=(2,2);R=((1,0),(0,1))
        def f(x):return prod(sum(a*b for a,b in zip(z,h))for z,h in zip(x,((1,1),(1,1),(3,1),(1,3))))
        self.assertEqual(ray_min(swap,f,(v,v),R),1)
        self.assertEqual(ray_min(swap,f,(v,v),R,True),F(1,5))
        self.assertEqual(ray_min(swap,f,(v,w),R),F(1,5))

    def test_alphabet(self):
        A=(1,0);B=(0,1)
        d={s:4 for s in product((0,1),repeat=3)}
        d[(0,0,1)]=7;d[(0,1,0)]=1
        f=product_score(d);g=cyclic(3)
        q,_=static(g,f,(A,B))
        self.assertEqual(q[A,],1)
        self.assertEqual(ray_min(g,f,(A,),(A,B)),F(1,4))

    def test_coefficients(self):
        rng=np.random.default_rng(102)
        for k in range(2,5):
            for n in range(5):
                x=rng.uniform(.01,3,(3,n,k))
                a=poly(x)
                p=np.zeros_like(a)
                for i in product(range(k),repeat=n):
                    l=tuple(i.count(j)for j in range(k))
                    p[:,bags(n,k).index(l)]+=np.prod(x[:,np.arange(n),i],axis=1)
                np.testing.assert_allclose(a,p,atol=1e-13)

    def test_all_paths(self):
        rng=np.random.default_rng(284)
        for m,b,r in [((2,2),2,2),((2,2),1,2),((2,2),4,2),((2,2),2,3),
                      ((1,2,1),2,2),((2,2,2),3,2),((3,3),2,2)]:
            n=sum(m);k=len(m)
            w=rng.integers(1,8,size=(n,k));R=rng.integers(1,12,size=(k,r))
            # The predictive alternative needs equal sums over outcomes for each latent label.
            R*=lcm(*map(int,R.sum(axis=1)))//R.sum(axis=1,keepdims=True)
            f,obs,prob=testlaw(m,w,R)
            self.assertEqual(len(set(obs)),r)
            widths=(b,)*(n//b)
            G=block_group(widths)
            st,orbits=static(G,f,obs)
            ad=online_direct(prob,widths)
            self.assertTrue(all(snell(orb,st)==1 and snell(orb,ad)==1 for orb in orbits))
            self.assertEqual(adaptive_snell(widths,prob,ad),1)
            e=np.eye(k,dtype=int).tolist()
            axes=tuple(tuple(map(int,x))for x in e)
            wide={p:float(ray_min(G,f,p,axes))for p in st}if n<=4 else None
            for y in prob:
                a=np.array([[obs.index(x)for x in y]])
                z=categorical(m,w[None],a,R,b,True)
                for key,ratio in [('static_finite',st),('adaptive_finite',ad)]+([('static',wide)]if wide else[]):
                    v=[float(ratio[y[:j]])for j in range(n+1)]
                    np.testing.assert_allclose(np.exp(z[key][0]),v,rtol=3e-12,atol=1e-13,err_msg=str((m,b,r,key)))
            if n==b:
                a=np.array([[obs.index(z)for z in y]for y in prob])
                W=np.repeat(w[None],len(a),axis=0)
                local=categorical(m,W,a,R,b)
                old=global_monitor(m,W,a,R)
                for k in ('static','adaptive'):
                    np.testing.assert_allclose(local[k],old['wide'],atol=1e-12)
                np.testing.assert_allclose(local['adaptive_finite'],old['finite'],atol=1e-12)

    def test_filtration(self):
        rng=np.random.default_rng(54)
        m=(4,4,4,4);n=sum(m)
        w=rng.uniform(.1,1,(5,n,4));x=rng.uniform(.1,1,(5,n,4))
        for b in [2,4]:
            t=monitor(m,w,x,b)
            scale=monitor(m,w*rng.uniform(.1,2,(5,n,1)),x*rng.uniform(.1,2,(5,n,1)),b)
            for k in t:
                np.testing.assert_allclose(t[k],scale[k],atol=1e-11)
            for j in (1,5,8,15):
                z=x.copy();z[:,j:]=rng.uniform(.1,2,z[:,j:].shape)
                q=monitor(m,w,z,b)
                for k in t:
                    np.testing.assert_array_equal(t[k][:,:j+1],q[k][:,:j+1])
            if b==2:
                np.testing.assert_allclose(t['static'][:,-1],smaller_groups(m,w,x)[1],atol=1e-12)
        with self.assertRaises(ValueError):monitor(m,w,x,3)
