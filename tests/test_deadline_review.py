import unittest
from deadline_review import analyze,HEADER

class TestDeadline(unittest.TestCase):
    def test_only_time_or_only_role(self):
        example='1,1100/0011,0|0|.5|.5,.5|.5|0|0,1,3\n2,1100,1|0|0|0,1|0|0|0,1,-'
        result=analyze(HEADER+'\n'+example)
        a,b=result['rows']
        self.assertEqual((a['witness'],a['extra'],a['role_tv'],a['intent_gain'],a['issued_gain']),
                         (True,False,0.,-.5,.5))
        self.assertEqual((b['witness'],b['extra'],b['role_tv']),(False,True,.5))
        self.assertEqual(result['summary']['hidden'],1)
        self.assertEqual(result['summary']['issued_gain_n'],1)
    def test_conservation(self):
        z=analyze(HEADER+'\n1,1100,1|0|0|0,0|0|1|0,1,4')['rows'][0]
        self.assertEqual((z['intent_gain'],z['within_gain'],z['between_gain']),(1.,.5,.5))
    def test_untestable(self):
        z=analyze(HEADER+'\n1,-,.2|.8,-,2,1')
        self.assertIsNone(z['rows'][0]['witness'])
        self.assertIsNone(z['summary']['intent_gain'])
        self.assertEqual(z['summary']['paired'],0)
    def test_validation(self):
        ok='9,01,.5|.5,1|0,1,2'
        for bad in [ok+'\n'+ok,'',ok.replace('9,','-1,'),ok.replace(',01,',',101,'),
                    ok.replace('1|0','1|0|0'),ok.replace('1|0','2|0'),ok.replace('1|0','NaN|0'),
                    ok.replace(',1,2',',0,1'),ok.replace(',1,2',',1,3'),ok.replace('01','00'),
                    ok.replace('1|0','0.49|0.49'),ok.replace('1|0','-0.1|1.1')]:
            with self.assertRaises(ValueError):analyze(HEADER+'\n'+bad)
    def test_long(self):
        history='10/'*210+'01'
        z=analyze(HEADER+'\n1,'+history+',1|0,1|0,1,-')
        self.assertEqual(z['rows'][0]['classes'],2)
        self.assertEqual(z['summary']['intent_gain'],0.)
if __name__=='__main__':unittest.main()
