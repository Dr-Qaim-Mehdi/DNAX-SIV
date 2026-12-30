"""Transmission damage: salvage quality for the proposed pipeline, ablations and comparison pipelines."""
from common import *
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import median_filter, uniform_filter, label
from skimage.metrics import structural_similarity as ssim
from dnax import cipher, legacy, metrics as M
def repair_impulse(x):
    m = median_filter(x, 3); return np.where(np.abs(x.astype(int) - m) > 40, m, x).astype(np.uint8)
def repair_erasure(x, bad):
    v = np.where(bad, 0, x).astype(float); w = (~bad).astype(float); out = v.copy(); r = 3
    todo = bad.copy()
    while todo.any() and r < 2 * max(x.shape):
        a, b = uniform_filter(v, r, mode="constant"), uniform_filter(w, r, mode="constant"); ok = todo & (b > 1e-9)
        out[ok] = a[ok] / b[ok]; todo &= ~ok; r = r * 2 + 1
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
def damage(c, kind, lv, rng):
    c = c.copy(); bad = np.zeros(c.shape, bool); H, W = c.shape
    if kind == "salt-pepper": bad = rng.random(c.shape) < lv; c[bad] = rng.choice(np.array([0, 255], np.uint8), int(bad.sum()))
    if kind == "bit-error": c ^= np.packbits(rng.random((H, W, 8)) < lv, axis=2)[..., 0]
    if kind == "crop":
        h, w = int(round(H * lv ** .5)), int(round(W * lv ** .5)); y, x = rng.integers(H - h + 1), rng.integers(W - w + 1); bad[y:y + h, x:x + w] = True; c[bad] = 0
    if kind == "row-loss": k = int(round(H * lv)); y = rng.integers(H - k + 1); bad[y:y + k] = True; c[bad] = 0
    if kind == "gaussian": c = np.clip(np.rint(c + rng.normal(0, lv, c.shape)), 0, 255).astype(np.uint8)
    return c, bad
CASES = [("salt-pepper", .01), ("salt-pepper", .05), ("salt-pepper", .1), ("salt-pepper", .2), ("bit-error", 1e-4), ("bit-error", 1e-3), ("bit-error", 1e-2), ("crop", .0625), ("crop", .125), ("crop", .25), ("crop", .5), ("row-loss", .1), ("row-loss", .25), ("gaussian", 1.), ("gaussian", 5.)]
def job(a):
    idx, name, im = a; rows = []
    t, c = cipher.encrypt(KEY, im, NONCE); t2, c2 = cipher.encrypt(KEY, im, NONCE, use_perm=False); L = legacy.Legacy(im.shape, "xor", True); cl = L.encrypt(im)
    P = {"DNAX-SIV": (c, lambda x: cipher.salvage(KEY, t, x)), "without permutation": (c2, lambda x: cipher.salvage(KEY, t2, x, use_perm=False)), "chained DNA cipher": (cl, L.decrypt)}
    for ci, (kind, lv) in enumerate(CASES):
        for s, (ct, D) in P.items():
            rng = np.random.default_rng([idx, ci]); d, bad = damage(ct, kind, lv, rng); r = D(d)
            if kind in ("crop", "row-loss"):
                # every pipeline gets the same repair with its own exact map of damaged output pixels
                if s == "DNAX-SIV": marks = cipher.unpermute(bad.astype(np.uint8), cipher.schedule(KEY, t, im.shape)[2]) > 0
                elif s == "chained DNA cipher":
                    b = bad.ravel(); e = np.zeros_like(b); e[1:] |= b[:-1]; e[:-1] |= b[1:]; e[-1] |= b[-1]; e[0] |= b[0]
                    marks = np.zeros_like(b); marks[L.perm] = e; marks = marks.reshape(im.shape)
                else: marks = bad
                f = repair_erasure(r, marks)
                lab, n = label(marks, np.ones((3, 3))); big = int(np.bincount(lab.ravel())[1:].max()) if n else 0
            else: f, big = repair_impulse(r), 0
            try: cipher.decrypt(KEY, t, d, NONCE); rej = 0
            except cipher.AuthenticationError: rej = 1
            rows.append(dict(scheme=s, image=name, damage=kind, level=lv, psnr_raw=M.psnr(im, r), ssim_raw=float(ssim(im, r)), psnr=M.psnr(im, f), ssim=float(ssim(im, f)), largest_hole=big, flagged=rej if s == "DNAX-SIV" else ""))
            if name == "kodim23" and (kind, lv) in (("crop", .25), ("salt-pepper", .1)): np.savez_compressed(RES / f"robust_{kind}_{s.split()[0]}.npz", c=d, raw=r, rep=f)
    return rows
if __name__ == "__main__":
    with ProcessPoolExecutor(4, initializer=__import__("numba").set_num_threads, initargs=(1,)) as ex:
        save("robust.csv", sum(ex.map(job, [(i, n, im) for i, (n, im) in enumerate(kodak().items())]), []))
