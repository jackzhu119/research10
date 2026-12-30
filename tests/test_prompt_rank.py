import unittest
import numpy as np
from itertools import combinations,product
from collections import Counter
from prompt_rank import distribution,exact_auc,interval


def compare(x,e):
    a=x[e==1][:,None]
    b=x[e==0]
    return int((a>b).sum()*2+(a==b).sum())


class PromptTest(unittest.TestCase):
    def test_distribution(self):
        for counts in [[2,1,3],[4,1,1,2],[4,5],[8]]:
            n=sum(counts)
            x=np.repeat(np.arange(len(counts)),counts)
            for r in range(n+1):
                brute=Counter()
                for take in combinations(range(n),r):
                    e=np.zeros(n,int);e[list(take)]=1
                    brute[compare(x,e)]+=1
                self.assertEqual(brute,distribution(counts,r))

    def test_strata(self):
        c=np.repeat([0,1],4)
        x=np.array([7,4,2,2,4,4,5,6])
        e=np.array([1,0,0,1,0,1,0,0])
        t=exact_auc(c,e,x)
        self.assertEqual(t['pairs'],7)
        z=[]
        for a,b in product(combinations(range(4),2),range(4,8)):
            y=np.zeros(8,int);y[list(a)+[b]]=1
            z.append(compare(x[:4],y[:4])+compare(x[4:],y[4:]))
        self.assertEqual(len(z),t['arrangements'])
        self.assertEqual(sum(abs(j-7)>=abs(t['double']-7)for j in z),t['two_sided'])
        u=exact_auc(1-c,e,10-x)
        self.assertAlmostEqual(t['auc']+u['auc'],1.)
        self.assertEqual(t['p'],u['p'])
        self.assertEqual(exact_auc(c,e,x*0)['p'],1.)
        np.testing.assert_allclose(interval(c,e,x*0,500),[.5,.5])

    def test_missing(self):
        with self.assertRaises(ValueError):exact_auc([0,1],[0,1],[5,3])
        with self.assertRaises(ValueError):exact_auc([0],[0],[.34])


if __name__=='__main__':unittest.main()
