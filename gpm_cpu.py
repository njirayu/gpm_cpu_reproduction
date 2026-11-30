"""Minimal CPU/NumPy re-implementation of the GPM artifact's core routines.

Mirrors upstream utils.py (sample_hclwe, GM, GPM, GPM_disginguishing_attack) and
theoretical_utils.py (get_sigma, get_pancake_epsilon_low) from
https://github.com/jvhs0706/GPM, with two deliberate changes:
  1. PyTorch/CUDA -> NumPy float64 on CPU.
  2. SageMath's exact discrete Gaussian sampler -> rounding a continuous
     Gaussian. For standard deviation s >= 8 the two distributions differ by
     less than exp(-2*pi^2*s^2) in total variation, which is far below float64
     resolution. In every experiment here s = sqrt((beta^2+gamma^2)/(2*pi))
     >= 2*sqrt(d)/sqrt(2*pi) >= 12.8, so the substitution is safe (and checked).
"""
import math
import numpy as np
from scipy.stats import norm


# ---------- theory (written from the paper's formulas, not copied) ----------
def get_sigma(eps, delta, sens=1.0):
    """Analytic calibration of the Gaussian mechanism: eps = D^2/(2s^2) - (D/s)*Phi^-1(delta)."""
    p = norm.ppf(delta)
    return sens / (p + math.sqrt(p * p + 2 * eps))


def pancake_eps_lower(sens, sigma, beta, gamma, delta):
    """Lower bound on the privacy cost of GPM against the key holder (Theorem 4.2, t = 0.25)."""
    x = -0.25 * (gamma / beta) * math.sqrt(0.5 * math.pi / (beta ** 2 + gamma ** 2))
    if x >= 0:
        return float("nan")
    log_cdf = -0.5 * x * x - math.log(-math.sqrt(0.5 * math.pi) * x)
    return math.log(0.25 * (1 - delta)) - log_cdf


# ---------- samplers ----------
def discrete_gaussian(rng, s, size=None):
    if s < 8:
        raise ValueError("rounding approximation of the discrete Gaussian needs s >= 8")
    return np.rint(rng.normal(0.0, s, size))


def unit_vector(rng, d):
    w = rng.standard_normal(d)
    return w / np.linalg.norm(w)


def gm(rng, q, sigma):
    return q + rng.normal(0.0, sigma, q.shape)


def gpm(rng, q, w, sigma, beta, gamma):
    """q + sqrt(2*pi)*sigma*hCLWE(w, beta, gamma), via the mixture-of-Gaussians form (Lemma 2.6)."""
    r2 = beta ** 2 + gamma ** 2
    v = rng.normal(0.0, sigma, q.shape)
    vw = v @ w
    v_slice = v - vw * w + vw * (beta / math.sqrt(r2)) * w   # shrink the component along w
    z = discrete_gaussian(rng, math.sqrt(r2 / (2 * math.pi)))
    mu = math.sqrt(2 * math.pi) * sigma * gamma * z / r2
    return q + v_slice + mu * w


def distinguishing_attack(rng, q0, q1, w, sigma, beta, gamma):
    """One run of the key holder's attack. Returns (success, l2_error)."""
    spacing = math.sqrt(2 * math.pi) * sigma * gamma / (beta ** 2 + gamma ** 2)
    b = int(rng.integers(0, 2))
    q = q1 if b else q0
    out = gpm(rng, q, w, sigma, beta, gamma)
    m = np.array([(q0 - out) @ w, (q1 - out) @ w]) / spacing
    dist = np.abs(m - np.rint(m))
    b_hat = 0 if dist[0] < dist[1] else 1
    return b_hat == b, float(np.linalg.norm(out - q))


def random_histograms(rng, d, n_records):
    """Histogram of n uniform records over d bins, and the same without the last record."""
    last = int(rng.integers(0, d))
    h_ = rng.multinomial(n_records - 1, np.full(d, 1.0 / d)).astype(np.float64)
    h = h_.copy()
    h[last] += 1.0
    return h, h_
