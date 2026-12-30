"""Baseline for Section 5.5: a standard stream cipher with a keyed pixel permutation and no DNA layer.
ChaCha20 provides both the pad and a uniformly random permutation of all pixels (argsort of 64-bit words).
Damage patterns, repair and metrics are those of exp_robust.py (same seeds), so results are directly comparable."""
from common import *
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import label
from skimage.metrics import structural_similarity as ssim
from dnax import cipher, metrics as M
from exp_robust import CASES, damage, repair_erasure, repair_impulse
BK = hashlib.sha256(KEY + b"baseline").digest()

def schedule(shape):
    n = shape[0] * shape[1]
    return cipher.chacha(BK, 0, n).reshape(shape), np.argsort(cipher.chacha(BK, 1, 8 * n).view("<u8"), kind="stable")

def encrypt(im):
    pad, perm = schedule(im.shape); return im.ravel()[perm].reshape(im.shape) ^ pad

def decrypt(c):
    pad, perm = schedule(c.shape); out = np.empty(c.size, np.uint8); out[perm] = (c ^ pad).ravel(); return out.reshape(c.shape)

def job(a):
    idx, name, im = a; rows = []; c = encrypt(im); assert (decrypt(c) == im).all(); perm = schedule(im.shape)[1]
    for ci, (kind, lv) in enumerate(CASES):
        rng = np.random.default_rng([idx, ci]); d, bad = damage(c, kind, lv, rng); r = decrypt(d)
        if kind in ("crop", "row-loss"):
            marks = np.zeros(im.size, bool); marks[perm] = bad.ravel(); marks = marks.reshape(im.shape)
            f = repair_erasure(r, marks); lab, n = label(marks, np.ones((3, 3))); big = int(np.bincount(lab.ravel())[1:].max()) if n else 0
        else: f, big = repair_impulse(r), 0
        rows.append(dict(scheme="stream cipher + permutation", image=name, damage=kind, level=lv, psnr_raw=M.psnr(im, r), ssim_raw=float(ssim(im, r)), psnr=M.psnr(im, f), ssim=float(ssim(im, f)), largest_hole=big, flagged=""))
    return rows

if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        save("robust_baseline.csv", sum(ex.map(job, [(i, n, im) for i, (n, im) in enumerate(kodak().items())]), []))
