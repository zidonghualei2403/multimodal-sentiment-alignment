import unittest
from types import SimpleNamespace
import numpy as np
from msa.identity import components,values
from msa.evidence import cue,selftest
from msa.matching import mapping,cues

class Timing(unittest.TestCase):
    def test_fit_uses_training_mask_only(self):
        selftest()

    def test_three_slot_identity(self):
        x=np.random.default_rng(391).normal(size=(1000,3,3))
        c=x-x.mean(1,keepdims=True)-x.mean(2,keepdims=True)+x.mean((1,2),keepdims=True)
        self.assertLess(max(values(c).values()),1.e-10)
        self.assertGreater(values(x)['cyclic_inverse'],1.e-3)
        g,h,_=components(c)
        self.assertTrue(np.allclose(g.sum(1),0.))
        self.assertTrue(np.allclose(h.sum(1),0.))

    def test_swap_keeps_utterance_and_window(self):
        rng=np.random.default_rng(7)
        group=np.repeat(np.arange(5),7)
        ok=rng.random(len(group))>.4
        q=SimpleNamespace(n=5,g=group,L=ok,z={'9U':rng.dirichlet([1,1,1],len(ok)),
                        '15U':rng.dirichlet([1,1,1],ok.sum())})
        m=mapping(q)
        np.testing.assert_array_equal(group,group[m['donor']])
        np.testing.assert_array_equal(ok,ok[m['donor']])
        v=cue(rng.normal(size=(len(ok),3,3)))
        u=cues(v,m['donor'])
        np.testing.assert_allclose(np.linalg.norm(v,axis=1),np.linalg.norm(u['direction'],axis=1))
        self.assertLessEqual(m['optimal'].sum(),m['random'].sum()+1.e-10)
