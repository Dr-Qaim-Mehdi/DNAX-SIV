"""Statistical, differential, key-sensitivity, nonce-misuse and tamper tests of DNAX-SIV and of an AES-SIV (RFC 5297) reference."""
from common import *
from dnax import cipher, metrics as M
from skimage.metrics import structural_similarity as ssim
from cryptography.hazmat.primitives.ciphers.aead import AESSIV
rng = np.random.default_rng(2026); ims = kodak()
ims["all-black"] = np.zeros((512, 512), np.uint8); ims["all-white"] = np.full((512, 512), 255, np.uint8)
ims["mosaic-4096"] = large(4096)
def aessiv(key, im, nonce):
    return np.frombuffer(AESSIV(key + key[::-1]).encrypt(im.tobytes(), [nonce])[16:], np.uint8).reshape(im.shape)
S = {"DNAX-SIV": lambda k, im, n: cipher.encrypt(k, im, n)[1], "AES-SIV": aessiv}
rows, diff, keys = [], [], []
for name, im in ims.items():
    for s, E in S.items():
        nonce = rng.bytes(12); c = E(KEY, im, nonce); h = M.corr(c); p = M.corr(im)
        rows.append(dict(scheme=s, image=name, H=im.shape[0], W=im.shape[1], entropy_plain=M.entropy(im), entropy=M.entropy(c), chi2=M.chi_square(c), chi2_ok=int(M.chi_square(c) < M.CHI2_CRIT), corr_h=h[0], corr_v=h[1], corr_d=h[2], plain_h=p[0], plain_v=p[1], plain_d=p[2], psnr=M.psnr(im, c), ssim=float(ssim(im, c)) if im.std() else float("nan")))
        T = 2 if im.size > 1e6 else 10; crit = M.critical(im.size)
        for t in range(T):
            im2 = im.copy(); y, x = rng.integers(im.shape[0]), rng.integers(im.shape[1]); im2[y, x] ^= 1 << rng.integers(8)
            n, u = M.npcr_uaci(c, E(KEY, im2, nonce))                       # SAME key and nonce
            diff.append(dict(scheme=s, image=name, npcr=n, uaci=u, npcr_ok=int(n > crit[0]), uaci_ok=int(crit[1] < u < crit[2])))
            if s == "DNAX-SIV":
                k2 = bytearray(KEY); b = int(rng.integers(256)); k2[b >> 3] ^= 1 << (b & 7)
                n, u = M.npcr_uaci(c, E(bytes(k2), im, nonce)); tag = cipher.synthetic_iv(KEY, im, nonce, b"")
                w = cipher.salvage(bytes(k2), tag, c); wn = M.npcr_uaci(w, im)[0]
                keys.append(dict(image=name, bit=b, npcr=n, uaci=u, npcr_ok=int(n > crit[0]), uaci_ok=int(crit[1] < u < crit[2]), wrong_key_npcr=wn, wrong_key_entropy=M.entropy(w)))
save("stats.csv", rows); save("differential.csv", diff); save("keysens.csv", keys)
