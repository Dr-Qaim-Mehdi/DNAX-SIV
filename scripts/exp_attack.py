"""Chosen-plaintext break of the fixed-keystream DNA class; metrics of the broken ciphers; keyless transform."""
from common import *
import time
from dnax import legacy, metrics as M, cipher
rows = []; ims = kodak()
V = {"DNA-XOR": ("xor", False), "DNA-ADD": ("add", False), "DNA-XOR + chaining": ("xor", True), "DNA-ADD + chaining": ("add", True)}
att, ora = {}, {}
for name, im in ims.items():
    for v, (op, ch) in V.items():
        k = (v, im.shape)
        if k not in att:
            L = legacy.Legacy(im.shape, op, ch); t = time.perf_counter(); A = legacy.Attack(L.encrypt, im.shape, ch); att[k] = (A, time.perf_counter() - t); ora[k] = L
        A, tb = att[k]; L = ora[k]; c = L.encrypt(im); t = time.perf_counter(); r = A.decrypt(c); td = time.perf_counter() - t
        im2 = im.copy(); y, x = im.shape[0] // 3, im.shape[1] // 3; im2[y, x] ^= 1
        n, u = M.npcr_uaci(c, L.encrypt(im2)); h = M.corr(c)
        rows.append(dict(cipher=v, image=name, queries=A.queries, build_s=tb, decrypt_s=td, exact=int((r == im).all()), wrong_pixels=int((r != im).sum()), entropy=M.entropy(c), chi2=M.chi_square(c), corr_h=h[0], corr_v=h[1], corr_d=h[2], npcr=n, uaci=u))
    c = legacy.keyless_forward(im); h = M.corr(c); r = legacy.keyless_invert(c)
    im2 = im.copy(); im2[y, x] ^= 1; n, u = M.npcr_uaci(c, legacy.keyless_forward(im2))
    rows.append(dict(cipher="Keyless two-level XOR", image=name, queries=0, build_s=0, decrypt_s=0, exact=int((r == im).all()), wrong_pixels=int((r != im).sum()), entropy=M.entropy(c), chi2=M.chi_square(c), corr_h=h[0], corr_v=h[1], corr_d=h[2], npcr=n, uaci=u))
save("attack.csv", rows)
# the same attack procedure against DNAX-SIV, with the nonce held fixed
im = ims["kodim23"]; A = legacy.Attack(lambda x: cipher.encrypt(KEY, x, NONCE)[1], im.shape, False)
c = cipher.encrypt(KEY, im, NONCE)[1]; A.pos %= im.size; r = A.decrypt(c)
g = legacy.Attack(ora[("DNA-XOR", im.shape)].encrypt, im.shape, False).decrypt(ora[("DNA-XOR", im.shape)].encrypt(im))
np.savez_compressed(RES / "attack_visual.npz", plain=im, legacy_c=ora[("DNA-XOR", im.shape)].encrypt(im), legacy_r=g, ours_c=c, ours_r=r)
dump("attack_ours.json", dict(correlation=float(np.corrcoef(r.ravel(), im.ravel())[0, 1]), match=float((r == im).mean())))
o = [float(np.corrcoef(r.ravel(), v.ravel())[0, 1]) for k, v in ims.items() if v.shape == im.shape and k != "kodim23"]
d = json.loads((RES / "attack_ours.json").read_text()); d.update(control_min=min(o), control_max=max(o), control_n=len(o)); dump("attack_ours.json", d)
