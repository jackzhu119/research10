from unittest import TestCase
import numpy as np
import pandas as pd
from test_observer import artificial
from axis_transfer import records,B,C,STRICT,logits

class AxisTransport(TestCase):
    def test_unseen_neutral_input(self):
        meta,x,y,u,n,h=artificial()
        meta.update(axis='2D',task='MIOSA1')
        a=records((meta,x,y,u,n,h,h+25))
        for i in range(0,50,2):
            z=a[i:i+2]
            self.assertEqual(sum(abs(t['request']) for t in z),1)
            self.assertEqual(sum(t['chosen'] for t in z),int(u[50+i//2]>0))
        x[50,max(STRICT)+1:]=30.;n[50]=10;u[:]=0
        x[51:]=10.;n[51:]=12
        b=records((meta,x,y,u,n,h,h+25))
        for i in (0,1):
            for k in ['D','B','C','Exchanged','Frozen','Prior','request']:
                self.assertEqual(a[i][k],b[i][k])
        g=pd.DataFrame(a)
        z=logits(g,{'Command':{'request':123.},'Drive':{'D':2.},'Joint':{'request':7.,'D':2.}})
        q=g.request==0
        np.testing.assert_array_equal(z['Joint'][q],z['Drive'][q])
        np.testing.assert_array_equal(z['Command'][q],z['Chance'][q])
    def test_window_lengths(self):
        for ids,(a,b) in zip([B,C,STRICT],[(-2960,-2120),(-1960,-1120),(-960,-120)]):
            np.testing.assert_array_equal(ids,np.arange((a+160)//40,b//40+1)+96)
