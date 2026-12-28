import unittest
import torch
from scripts.merge_features import reduce
from src.anchors.select import distinctive
from src.calibration.bias import additive

class MergeTest(unittest.TestCase):
    def test_conservation(self):
        torch.manual_seed(42)
        x=torch.randn(576,32)
        for k in (64,128):
            direct=torch.arange(k//2)
            for m in ("M2","M3","M4"):
                z=reduce(x,direct,m,k)
                self.assertEqual(z.source.shape,(k,576))
                self.assertEqual(int(z.sizes.sum()),576)
                self.assertTrue((z.source.sum(0)==1).all())
                for row in range(k):
                    members=z.source[row].nonzero().flatten()
                    self.assertEqual(int(z.positions[row]),int(members[(len(members)-1)//2]))
                    torch.testing.assert_close(z.features[row],x[members].mean(0),atol=1e-6,rtol=1e-5)

    def test_mask_direction_and_sentinel(self):
        c=torch.tensor([[1.,1.,-1.],[1.,1.,-1.],[-1.,-1.,1.]])
        self.assertEqual(distinctive(c,1)[1].tolist(),[1.,1.,-1.])
        self.assertEqual(distinctive(c,1,True)[1].tolist(),[1.,1.,-2.])

    def test_causal_prefill_and_decode_bias(self):
        pos=torch.tensor([0,2,5])
        sizes=torch.tensor([1.,4.,2.])
        freq=10000**(-torch.arange(32,dtype=torch.float32)/32)
        pre=additive(pos,sizes,freq,torch.float32,True)[0,0]
        self.assertTrue(torch.isneginf(pre[0,1:]).all())
        torch.testing.assert_close(pre.diagonal(),sizes.log())
        dec=additive(pos,sizes,freq,torch.float32,False)[0,0]
        torch.testing.assert_close(dec.flatten(),sizes.log())
