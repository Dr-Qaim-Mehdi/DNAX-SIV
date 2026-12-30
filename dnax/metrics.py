import numpy as np
from scipy.stats import norm, chi2

def entropy(c):
    p = np.bincount(c.ravel(), minlength=256) / c.size; p = p[p > 0]
    return float(-(p * np.log2(p)).sum())
def chi_square(c):
    e = c.size / 256
    return float(((np.bincount(c.ravel(), minlength=256) - e) ** 2 / e).sum())
CHI2_CRIT = float(chi2.ppf(.95, 255))
def corr(c):
    x = c.astype(np.float64)
    f = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if a.std() and b.std() else float("nan")
    return f(x[:, :-1], x[:, 1:]), f(x[:-1], x[1:]), f(x[:-1, :-1], x[1:, 1:])
def npcr_uaci(a, b):
    return float((a != b).mean() * 100), float(np.abs(a.astype(int) - b.astype(int)).mean() / 255 * 100)
def critical(n, alpha=.05):
    """Wu et al. critical values: one-sided NPCR bound and two-sided UACI interval, in percent."""
    F = 255
    npcr = (F - norm.ppf(1 - alpha) * np.sqrt(F / n)) / (F + 1)
    mu = (F + 2) / (3 * F + 3); sd = np.sqrt((F + 2) * (F * F + 2 * F + 3) / (18 * (F + 1) ** 2 * F * n))
    z = norm.ppf(1 - alpha / 2)
    return npcr * 100, (mu - z * sd) * 100, (mu + z * sd) * 100
def psnr(a, b):
    m = ((a.astype(float) - b.astype(float)) ** 2).mean()
    return float("inf") if m == 0 else float(10 * np.log10(255 ** 2 / m))
