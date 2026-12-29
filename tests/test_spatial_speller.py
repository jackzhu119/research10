"""Independent finite-geometry tests. No data files required."""
import unittest
import csv
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from spatial_speller import family,original,verify,schedule,export


class Space(unittest.TestCase):
    def test_distribution(self):
        for mode in ['sides','all']:
            f=family(mode)
            self.assertEqual(f.shape,(36,60,36))
            ref=Counter(map(tuple,original(mode).T))
            self.assertEqual(len(ref),36)
            for i in range(36):
                self.assertEqual(Counter(map(tuple,f[:,:,i])),ref)
            self.assertTrue(np.all(f.sum(0)==6))

    def test_separation(self):
        for mode,dmin in [('sides',16),('all',14)]:
            for m in family(mode):
                for q in np.split(m,5):
                    self.assertEqual(len(set(map(tuple,q.T))),36)
                self.assertGreaterEqual(min(np.diff(np.where(r)[0]).min() for r in m.T),3)
                x=m.reshape(60,6,6)
                self.assertFalse((x[:,1:,:]*x[:,:-1,:]).any())
                self.assertFalse((x[:,:,1:]*x[:,:,:-1]).any())
                if mode=='all':
                    for s in [-1,1]:
                        self.assertFalse((x*np.roll(x,(1,s),axis=(1,2))).any())
                d=np.sum(m.T[:,None]!=m.T[None,:],axis=2)
                self.assertEqual(d[np.triu_indices(36,1)].min(),dmin)

    def test_corrupt(self):
        m=original('all')
        m[0]=m[1]
        with self.assertRaises(ValueError):verify(m,'all')
        with self.assertRaises(ValueError):list(schedule(0,'all'))
        with self.assertRaises(ValueError):list(schedule(1,'x'))

    def test_file(self):
        with TemporaryDirectory()as p:
            path=Path(p)/'output.csv'
            export(path,2,'sides',9)
            with path.open()as h:
                rows=list(csv.reader(h))
            self.assertEqual(len(rows),121)
            self.assertEqual(rows[0][:3],['command','sequence','slot'])
            for line,(i,t) in zip(rows[1:],enumerate(np.vstack(list(schedule(2,'sides',9))))):
                self.assertEqual(list(map(int,line[:3])),[i//60+1,i//12%5+1,i%12+1])
                self.assertEqual(list(map(int,line[3:])),list(np.flatnonzero(t)+1))
            with self.assertRaises(FileExistsError):export(path,2,'sides')
