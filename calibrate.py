"""Calibrated confidence from a raw similarity score — T-norm + Gaussian-CDF.

These constants (impostor cohort, null mean/std) are computed once at export time
and baked into the ONNX graph as initializers, so the client just reads
`confidence_pct` and thresholds one number. This is the pure-numpy reference.

Run:  python calibrate.py        (needs numpy)
"""
import numpy as np
from math import erf, sqrt

# --- constants baked into the ONNX graph at export time ---
COHORT = np.array([0.10, 0.05, 0.12, 0.08, 0.02, 0.15, 0.09, 0.07, 0.11, 0.06])  # impostor cosines
COHORT_MEAN, COHORT_STD = COHORT.mean(), COHORT.std() + 1e-9
IMPOSTOR_Z_MEAN, IMPOSTOR_Z_STD = 0.0, 1.0  # null distribution of z-scores

def t_norm(cosine: float) -> float:
    """Normalize a raw cosine against the impostor cohort -> stable z-score."""
    return (cosine - COHORT_MEAN) / COHORT_STD

def gaussian_cdf(z: float, mu: float, sigma: float) -> float:
    return 0.5 * (1.0 + erf((z - mu) / (sigma * sqrt(2.0))))

def confidence_pct(cosine: float) -> float:
    """Map a raw cosine similarity to a calibrated confidence in [0, 100]."""
    z = t_norm(cosine)
    return 100.0 * gaussian_cdf(z, IMPOSTOR_Z_MEAN, IMPOSTOR_Z_STD)

if __name__ == "__main__":
    print("cosine ->  z-score -> confidence")
    for c in [0.05, 0.30, 0.55, 0.80, 0.95]:
        print(f"  {c:.2f}   {t_norm(c):+6.2f}     {confidence_pct(c):5.1f}%")
