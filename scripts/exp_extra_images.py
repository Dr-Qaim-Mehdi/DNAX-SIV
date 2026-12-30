"""Images beyond the Kodak set: medical/biological, astronomical and document images bundled with scikit-image.
For each image: statistics and differential tests of DNAX-SIV, and the generic attack on two DNA-XOR variants.
Writes results/extra_images.csv."""
from common import *
from concurrent.futures import ProcessPoolExecutor
import skimage.data as sd
from skimage.color import rgb2gray
from skimage.util import img_as_ubyte
from dnax import cipher, legacy, metrics as M

SET = [("retina", "medical", sd.retina), ("microaneurysms", "medical", sd.microaneurysms), ("shepp_logan_phantom", "medical", sd.shepp_logan_phantom),
       ("cell", "medical", sd.cell), ("immunohistochemistry", "medical", sd.immunohistochemistry), ("moon", "astronomical", sd.moon),
       ("hubble_deep_field", "astronomical", sd.hubble_deep_field), ("page", "document", sd.page), ("text", "document", sd.text)]

def gray(im):
    if im.ndim == 3: im = rgb2gray(im)
    return np.ascontiguousarray(img_as_ubyte(im) if im.dtype != np.uint8 else im)

def job(a):
    i, (name, kind, f) = a; im = gray(f()); rng = np.random.default_rng([2027, i]); crit = M.critical(im.size)
    t, c = cipher.encrypt(KEY, im, NONCE); h = M.corr(c); n_, u_ = [], []
    for _ in range(10):                                   # one-bit plaintext changes, SAME key and nonce
        im2 = im.copy(); y, x = rng.integers(im.shape[0]), rng.integers(im.shape[1]); im2[y, x] ^= 1 << int(rng.integers(8))
        n, u = M.npcr_uaci(c, cipher.encrypt(KEY, im2, NONCE)[1]); n_.append(n); u_.append(u)
    row = dict(image=name, kind=kind, H=im.shape[0], W=im.shape[1], entropy_plain=M.entropy(im), entropy=M.entropy(c), chi2=M.chi_square(c),
               max_abs_corr=float(np.max(np.abs(h))), plain_corr_h=M.corr(im)[0], npcr=float(np.mean(n_)), uaci=float(np.mean(u_)),
               npcr_pass=int(sum(n > crit[0] for n in n_)), uaci_pass=int(sum(crit[1] < u < crit[2] for u in u_)), trials=10)
    for v, ch in (("DNA-XOR", False), ("DNA-XOR + chaining", True)):
        L = legacy.Legacy(im.shape, "xor", ch); A = legacy.Attack(L.encrypt, im.shape, ch); r = A.decrypt(L.encrypt(im))
        row[f"{v} queries"] = A.queries; row[f"{v} exact"] = int((r == im).all()); row[f"{v} entropy"] = M.entropy(L.encrypt(im))
    return row

if __name__ == "__main__":
    with ProcessPoolExecutor(4, initializer=__import__("numba").set_num_threads, initargs=(1,)) as ex:
        rows = list(ex.map(job, enumerate(SET)))
    save("extra_images.csv", rows)
    import pandas as pd; print(pd.DataFrame(rows).round(4).to_string())
