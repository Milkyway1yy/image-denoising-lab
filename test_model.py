import unittest,torch
from experiment import DnCNN,metrics,noise,images
class DenoiseTests(unittest.TestCase):
    def test_residual_identity(self):
        m=DnCNN()
        for p in m.parameters():p.data.zero_()
        x=torch.rand(2,1,16,19);self.assertTrue(torch.equal(m(x),x))
    def test_reproducible_noise(self):
        x=images(2,1);self.assertTrue(torch.equal(noise(x,25,2),noise(x,25,2)))
        self.assertAlmostEqual(metrics(x,x)['ssim_box7'],1,places=5)
if __name__=='__main__':unittest.main()
