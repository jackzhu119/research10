import unittest,sys,zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'audit'))
from drive_pack import plan,make,verify,restore,path_ok,digest

class TestBundles(unittest.TestCase):
    def test_roundtrip(self):
        with TemporaryDirectory() as d:
            root=Path(d);src=root/'source';src.mkdir();p=src/'trial';p.mkdir()
            (p/'a.zip').write_bytes(bytes(range(256))*25)
            (p/'b.csv').write_text('sample,source\n1,control')
            (p/'c').write_bytes(b'')
            task=plan(src,['trial'],'C',bound=.002)
            self.assertEqual(len(task['groups']),4)
            out=root/'volumes'
            files=[out/make(src,task,j,out)['name'] for j in range(4)]
            dest=root/'recovered'
            with self.assertRaises(ValueError):restore(files[:-1],dest)
            self.assertEqual(restore(files[::-1],dest),3)
            for f in p.glob('*'):self.assertEqual(digest(f),digest(dest/'trial'/f.name))
            (dest/'trial'/'a.zip').write_text('unrelated')
            with self.assertRaises(FileExistsError):restore(files,dest)
            prior=plan(src,['trial'],'C',skip={digest(p/'a.zip'):'old_key'})
            self.assertEqual(len(prior['reused']),1)
            with zipfile.ZipFile(files[0],'a') as z:z.writestr('extra',b'123')
            with self.assertRaises(ValueError):verify(files[0])
    def test_names(self):
        for k in ('../x','/x','./','a//b','C:/Data','a/../../bad','x\\a'):
            self.assertFalse(path_ok(k))
