import unittest
import numpy as np
import torch
from model import DnCNN
from metrics import scores


class ProtocolTests(unittest.TestCase):
    def test_residual_contract(self):
        torch.manual_seed(3)
        m = DnCNN().eval()
        x = torch.rand(1, 1, 16, 19)
        with torch.no_grad():
            torch.testing.assert_close(m(x), x - m.predict_noise(x))
        self.assertEqual(sum(p.numel() for p in m.parameters()), 556097)

    def test_psnr_and_ssim(self):
        a = np.full((16, 16), 0.5)
        r = scores(a, a + 0.1)
        self.assertAlmostEqual(r["psnr_db"], 20, places=8)
        self.assertAlmostEqual(scores(a, a)["ssim"], 1, places=8)

    def test_no_clipping(self):
        a = np.ones((16, 16))
        r = scores(a, a + 0.1)
        self.assertGreater(r["mse"], 0)
