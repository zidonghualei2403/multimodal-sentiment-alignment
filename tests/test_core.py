"""Tests use generated arrays only. They never access a corpus."""
from types import SimpleNamespace
from unittest import TestCase
from importlib.util import find_spec
import unittest
import numpy as np
from msa.alignment import words, angle, rotate, encode
from msa.direct import estimate, ratio, fit_gains, corrected_center, predict_grid
from msa.metrics import source_intervals, choice_bounds, paired_losses

def fixture():
    rng=np.random.default_rng(42)
    n=20
    long=np.arange(n)%2==1
    def values(m):
        y=rng.normal(size=(m,3,7))
        u=rng.dirichlet([1.,1.,1.],size=m)
        b=np.broadcast_to(-.5*(np.arange(3)[:,None]-np.arange(3)[None,:])**2,(m,3,3))
        return dict(B=b,C=rng.normal(size=b.shape),U=u,Y=y-y.mean(1,keepdims=True),onlyA=np.zeros_like(y))
    z={}
    for prefix,m in [('9',n),('15',sum(long))]:
        z.update({prefix+k:v for k,v in values(m).items()})
    return SimpleNamespace(g=np.arange(n),scale=np.ones((n,7)),L=long,z=z)

class Core(TestCase):
    def test_zero_lip(self):
        x=fixture()
        for a in ['9C','15C']:x.z[a].fill(0)
        np.testing.assert_allclose(words(x,'new'),words(x,'audio_order'),atol=2e-6)

    def test_norm(self):
        x=fixture().z
        t=angle(x['9B'],x['9C'])
        y=x['9Y']
        np.testing.assert_allclose(rotate(rotate(y,t),-t),y,atol=1e-11)
        np.testing.assert_allclose((y*y).sum(1),(rotate(y,t)**2).sum(1),atol=1e-11)

    def test_scales(self):
        a,b=np.random.default_rng(3).normal(size=(2,9,7))
        signed=encode(a,b,True)
        np.testing.assert_allclose(signed[:,:7]+signed[:,7:14],a,atol=1e-6)
        np.testing.assert_allclose(signed[:,:7]-signed[:,7:14],b,atol=1e-6)
        np.testing.assert_array_equal(encode(a,b,False),encode(b,a,False))
        x=fixture()
        self.assertEqual(words(x,'new').shape,(20,28))
        self.assertTrue(np.all(words(x,'new')[~x.L,7:14]==0))

    def test_reject_overlap_and_fit(self):
        rng=np.random.default_rng(9)
        video=np.repeat(np.arange(12),3)
        s=rng.normal(size=(len(video),3))
        y=np.tile(np.array([0.,.6,-2.]),12)
        x={k:rng.normal(size=(len(video),18))for k in ('T','A','V','Tword','Aword')}
        test={k:v[:4]for k,v in x.items()}
        fold=video%4
        with self.assertRaises(ValueError):
            estimate(s,x,y,np.arange(len(y))%4,video,s[:4],test)
        simple,full=estimate(s,x,y,fold,video,s[:4],test)
        rel=ratio(simple[0],full[0])
        co=fit_gains(s,y,rel)
        a=corrected_center(s[:4],ratio(simple[1],full[1]),co)
        self.assertLessEqual(np.max(abs(a-s[:4])),.20000001)
        self.assertTrue(np.all(a*s[:4]>=0))

    def test_constant_grid(self):
        x=np.ones(7);b=np.ones((7,3))
        grid=np.ones((8,3,3,7))
        out=predict_grid(grid,b,x*.5,x,3)
        np.testing.assert_allclose(out['true'],np.broadcast_to(out['off'],(8,7)))

    def test_clusters_not_repetitions(self):
        y=np.zeros(4)
        p=np.ones((4,3,3,4));r=p.copy();r[0]=0;r[1:]+=1
        gain=paired_losses(y,p,r)
        stats=source_intervals(np.array([0,1,1,1]),gain[:,None],500,1)
        self.assertAlmostEqual(stats['mean'][0],.5)
        self.assertAlmostEqual(stats['video_mean'][0],0.)

    def test_oracle(self):
        best,lower=choice_bounds(np.array([1.,2.]),np.array([0.,1.]),np.array([3.,1.5]))
        np.testing.assert_allclose(best,[1.,.5])
        np.testing.assert_allclose(lower,[0.,.5])

    @unittest.skipUnless(find_spec('torch'),'Optional PyTorch dependency')
    def test_heads(self):
        import torch
        from msa.heads import PrePool,Hurdle
        torch.set_num_threads(1);torch.manual_seed(17)
        inp=[torch.randn(3,4,d)for d in [1024,1024,52,28]]
        mask=torch.tensor([[1,1,1,1],[1,1,0,0],[1,0,0,0]],dtype=torch.bool)
        for nn in [PrePool('three'),Hurdle('three')]:
            val=nn(*inp,mask)
            loss=nn.objective(val,torch.tensor([0.,.5,-1.]),torch.arange(3))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertIsNotNone(nn.time.weight.grad)
