"""Regression tests for the paired P300 offline diagnostics."""
from pathlib import Path
import json,unittest,subprocess,shutil
import numpy as np
import protocol_review as r


def sample():
    return r.HEAD+'\n'+''.join(f'{int(j==0)},.5,{(i+j)%2},{i},{i//2},{j},0,{i*9+j}\n'
                              for i in range(6)for j in range(4))


def invalids(text):
    yield text.replace('truth','y')
    yield text.replace('.5','NaN',1)
    yield text.replace('.5','1e500',1)
    yield text.replace('.5','',1)
    yield text.replace('.5','3;foo',1)
    yield text.replace(',0,0,0,0,0,0',',0,0,0,0,0,-1',1)
    yield text.replace('1,.5','2,.5',1)
    yield text.replace('1,.5','0,.5',1)
    yield text.replace(',0,0,0,0,0,0',',0,0,0,1,0,0',1)
    yield text.replace(',0,0,0,0,0,0',',0,0,1,0,0,0',1)
    yield text.replace(',0,0,0,0,0,0',',0,0,0,0,1,0',1)
    yield '\n'.join(text.splitlines()[:-1])
    data=r.parse(text)
    for ids in (data['truth'],np.zeros(24,int)):
        yield r.encode(dict(data,fold=ids))


class TestProtocol(unittest.TestCase):
    def test_sensitivity_and_output_integrity(self):
        text=sample()
        v,revision=r.plan(text,4,1,2)
        self.assertEqual(v['before']['lookup'],1.)
        self.assertEqual(v['before']['eeg'],.5)
        self.assertEqual(v['before']['joint'],1.)
        self.assertEqual(v['before']['touch'],24)
        self.assertEqual(v['before']['edges'],18)
        self.assertEqual(v['after']['touch'],0)
        for k in ['quota','lookup']:self.assertEqual(v['after'][k],.5)
        self.assertNotIn('eeg',v['after'])
        self.assertIsNone(r.parse(revision)['score'])
        self.assertEqual(v['exact_balanced_exposed_rounds'],2)
        self.assertEqual(sorted(v['whole_block_rounds']),[2,4])
        a=r.parse(text)
        for f in ('truth','slot','cycle','command','run','start'):
            np.testing.assert_array_equal(r.parse(revision)[f],a[f])

    def test_split_is_not_equivalent_to_training_key_access(self):
        a=r.parse(sample());u=a['fold']
        u[2::4]=0
        b=r.inspect(a,4,1,1)
        self.assertEqual(b['blockRows'],24)
        self.assertEqual(b['covered'],18)
        self.assertEqual(b['touch'],0)
        self.assertEqual(b['eeg'],.5)
        a['command']=a['cycle']
        b=r.inspect(a,4,1,1)
        self.assertEqual((b['blockRows'],b['covered']),(24,0))

    def test_shifted_and_conflicting(self):
        a=r.parse(sample())
        a['truth'][:4]=[0,1,0,0]
        a['fold']=a['cycle']%2
        b=r.inspect(a,4,1,5)
        self.assertEqual(b['stable'],0)
        self.assertEqual(b['wrong'],4)
        self.assertEqual(b['conflict'],0)
        a['command'][:]=0
        b=r.inspect(a,4,1,5)
        self.assertGreater(b['conflict'],0)
        c,w=r.plan(r.encode(a),4,1,2)
        self.assertIsNone(w)
        self.assertIsNone(c['after'])

    def test_invalid(self):
        for x in invalids(sample()):
            with self.assertRaises(ValueError):r.plan(x,4,1,2)
        for args in [(1,5,12,2,5),(12,5,12,0,5),(12,5,65,1,3)]:
            with self.assertRaises(ValueError):r.forecast(*args)

    def test_known_laws(self):
        v=r.forecast(12,5,12,2,5)
        self.assertAlmostEqual(v['stratified'][1],.8837972568509386)
        self.assertAlmostEqual(v['rows']['minimum'][1],47/72)
        self.assertEqual(v['exposed'],10)
        self.assertEqual(v['wholeBlock'],[15,15,10,10,10])
        self.assertEqual(r.forecast(13,1,12,2,5)['rows']['event'],[0.,.5])

    @unittest.skipUnless(shutil.which('node'),'Node required')
    def test_browser_rejections_and_ties(self):
        root=Path(__file__).resolve().parents[1]
        source="""
        const A=require('./audit/impactkit/Audit.js');
        let [good,...bad]=JSON.parse(require('fs').readFileSync(0,'utf-8'));
        for(let t of bad){
          let accepted=true;try{A.evaluate(t,4,1,2)}catch(e){accepted=false}
          if(accepted)throw new Error('Should have rejected input')
        }
        console.log(JSON.stringify(A.evaluate(good,4,1,2)));
        """
        t=sample()
        a=r.parse(t);a['fold'][2::4]=0
        z=subprocess.run(['node','-e',source],input=json.dumps([r.encode(a),*invalids(t)]),
                         text=True,capture_output=True,cwd=root,check=True)
        results=json.loads(z.stdout)
        self.assertEqual(results['before'],r.inspect(a,4,1,2))
        self.assertIsNone(r.parse(results['revised'])['score'])


if __name__=='__main__':unittest.main()
