import unittest
import numpy as np
from startup_moments import entry,Buffer,location_scale
from shin_source import field_value
from shin_signal import spectral,align,montage

class Test(unittest.TestCase):
    def test_mask(self):
        seq=np.arange(1,31).reshape(6,5).astype(np.uint8)
        field=(17,1,5)
        out=field_value(seq,field)
        self.assertEqual(list(out),[(int.from_bytes(row[1:].tobytes(),'little')>>5)&131071 for row in seq])
    def test_implementation(self):
        rng=np.random.default_rng(800)
        a=rng.normal(size=125)
        f=b=a-a.mean()
        e=f@f/len(f)
        c=[1.]
        for _ in range(16):
            u,v=f[1:],b[:-1]
            k=-2*(u@v)/(u@u+v@v)
            c=np.r_[c,0.]+k*np.r_[0.,c[::-1]]
            f,b=u+k*v,v+k*u
            e*=1-k*k
        grid=8.125+.25*np.arange(20)
        y=np.polynomial.polynomial.polyval(np.exp(-2j*np.pi*grid/250),c)
        expected=np.mean(e/abs(y)**2)*10/250
        np.testing.assert_allclose(spectral(np.stack([a,np.ones_like(a)])),[expected,0],rtol=1.e-11)
        x=np.arange(64.).reshape(4,16)
        np.testing.assert_allclose(align(x)[1],np.full(16,16.))
        np.testing.assert_array_equal(np.ones(16)@montage(),np.zeros(2))
    def test_full_and_unfilled(self):
        rng=np.random.default_rng(802)
        for k in range(1,17):
            v=rng.normal(size=k)
            z=entry(v,16)
            x=v.copy()
            if k<16:x[-1]=0.
            np.testing.assert_allclose(z[1],[x.mean(),(x*x).mean()],atol=1.e-13)
            np.testing.assert_allclose(z[0],[v.mean(),(v*v).mean()])
        state=Buffer(4)
        state.update(1,[1,2])
        self.assertEqual(state.mean()[1,0],.5)
        state.update(2,[3,4,5])
        self.assertAlmostEqual(state.mean()[1,0],(.5+7/3)/2)
        state.update(1,[3,4])
        self.assertAlmostEqual(state.mean()[1,0],(2.5+7/3)/2)
        state.update(2,[6])
        np.testing.assert_array_equal(state.mean()[1],state.mean()[0])
        u,s=location_scale(state.mean())
        self.assertAlmostEqual(u[1],3.5)
    def test_invariance(self):
        a=np.array([.1,1.,-3.,2.])
        def z(a,m,t):
            mu,sd=location_scale(entry(a,m))
            return (t-mu)/sd
        np.testing.assert_allclose(z(a,4,1.)[:4],z(a+2,4,3.)[:4])
        self.assertNotAlmostEqual(z(a,5,1.)[1],z(a+2,5,3.)[1])
        np.testing.assert_allclose(z(a,5,1.)[1],z(7*a,5,7.)[1])
    def test_censoring(self):
        from shin_signal import supported
        for n in range(1,6):
            x=np.arange(n)*2+1.
            p=np.cumsum(x)+2047.5
            for pose in [p,p[:-1]]:
                a,b=supported(x,pose)
                np.testing.assert_array_equal(a,b)
                self.assertEqual(len(a),max(n-2,0))
