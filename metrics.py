import math
import numpy as np
from skimage.metrics import structural_similarity

SSIM_OPTIONS = dict(
    data_range=1.0,
    gaussian_weights=True,
    sigma=1.5,
    win_size=11,
    use_sample_covariance=False,
    K1=0.01,
    K2=0.03,
    channel_axis=None,
)


def scores(clean, estimate):
    a, b = clean.astype(np.float64), estimate.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    return {
        "mse": float(mse),
        "psnr_db": float(-10 * math.log10(mse)) if mse else float("inf"),
        "ssim": float(structural_similarity(a, b, **SSIM_OPTIONS)),
    }
