"""The generic base-level attack applied, unchanged, to two published DNA ciphers (dnax/published.py)."""
from common import *
import math, time
import hashlib
from dnax import published as P, metrics as M, legacy

def crop(im, h, w):
    r, c = (im.shape[0] - h) // 2, (im.shape[1] - w) // 2
    return np.ascontiguousarray(im[r:r + h, c:c + w])

def dedicated(name, h, w):  # chosen images needed by the earlier dedicated attacks
    if name == "SQ15": return math.ceil(math.log(4 * h * w, 4))                       # Wen et al. 2019, Eq. 10
    return 2 if h == 4 * w else math.ceil(max(4 * w / h, h / (4 * w))) + 1            # Zhu & Zhu 2021, Sec. 3.3

C = {"SQ15": (P.sq15_encrypt, P.sq15_undiffuse), "ZGW13": (P.zgw13_encrypt, None)}
cases = [("SQ15", 256, 256), ("ZGW13", 256, 256), ("ZGW13", 512, 128), ("ZGW13", 512, 96)]
ims = kodak(); rows = []
for name, h, w in cases:
    enc, pre = C[name]
    t = time.perf_counter(); A = P.BaseAttack(enc, (h, w), pre); tb = time.perf_counter() - t
    for k, im in ims.items():
        s = crop(im, h, w); c = enc(s); r = A.decrypt(c)
        s2 = s.copy(); s2[h // 3, w // 3] ^= 1; n, u = M.npcr_uaci(c, enc(s2)); cr = M.corr(c)
        rows.append(dict(cipher=name, h=h, w=w, image=k, queries=A.queries, dedicated=dedicated(name, h, w), build_s=tb,
                         exact=int((r == s).all()), wrong_pixels=int((r != s).sum()), entropy=M.entropy(c), chi2=M.chi_square(c),
                         corr_h=cr[0], corr_v=cr[1], corr_d=cr[2], npcr=n, uaci=u))
    print(name, h, w, "queries", A.queries, "dedicated", dedicated(name, h, w), "exact", sum(x["exact"] for x in rows[-24:]), "/24", f"{tb:.2f}s")
save("published.csv", rows)
# Outside the scope of Corollary 2: the DNA-XOR variant with key streams derived from SHA-256 of the image.
def hk(img):
    h = np.frombuffer(hashlib.sha256(img.tobytes()).digest(), "<u4") / 2 ** 32
    return tuple(x for i in range(3) for x in (.1 + .8 * h[2 * i], .1 + .3 * h[2 * i + 1]))
im = ims["kodim23"]; E = lambda x: legacy.Legacy(x.shape, "xor", False, hk(x)).encrypt(x)
A = legacy.Attack(E, im.shape, False); A.pos %= im.size; r = A.decrypt(E(im))
dump("published_hash.json", dict(match=float((r == im).mean()), correlation=float(np.corrcoef(r.ravel(), im.ravel())[0, 1]), queries=A.queries))
print("hash-keyed:", json.loads((RES / "published_hash.json").read_text()))
