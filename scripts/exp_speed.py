"""Median wall-clock encryption time. Run alone. usage: exp_speed.py"""
from common import *
import time, numba, platform, subprocess
from dnax import cipher, legacy
from cryptography.hazmat.primitives.ciphers.aead import AESSIV, AESGCM, ChaCha20Poly1305
def med(f, r):
    f(); t = []
    for _ in range(r): a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
    return float(np.median(t)) * 1e3
rows = []
for n in (512, 1024, 2048, 4096, 8192):
    im = large(n); r = {512: 21, 1024: 15, 2048: 9, 4096: 5, 8192: 3}[n]; b = memoryview(im).cast("B")
    def go(name, f, rr=r): m = med(f, rr); rows.append(dict(size=n, scheme=name, ms=m, MBps=n * n / m / 1e3))
    for th in (1, 4):
        numba.set_num_threads(th)
        go(f"DNAX-SIV encrypt, {th} thread{'s'[:th > 1]}", lambda: cipher.encrypt(KEY, im, NONCE))
        t, c = cipher.encrypt(KEY, im, NONCE); go(f"DNAX-SIV decrypt, {th} thread{'s'[:th > 1]}", lambda: cipher.decrypt(KEY, t, c, NONCE))
    numba.set_num_threads(1)
    go("AES-256-GCM", lambda: AESGCM(KEY).encrypt(NONCE, b, None)); go("ChaCha20-Poly1305", lambda: ChaCha20Poly1305(KEY).encrypt(NONCE, b, None)); go("AES-SIV", lambda: AESSIV(KEY * 2).encrypt(b, [NONCE]))
    if n <= 2048: go("DNA-XOR, chaotic keystream", lambda: legacy.Legacy(im.shape).encrypt(im), 3)
    if n == 4096:
        T = cipher.synthetic_iv(KEY, im, NONCE, b""); pad, ru, pe = cipher.schedule(KEY, T, im.shape); q = cipher.permute(im, pe)
        dump("speed_stages.json", {"Synthetic IV (HMAC-SHA-256)": med(lambda: cipher.synthetic_iv(KEY, im, NONCE, b""), 5), "Key schedule (ChaCha20)": med(lambda: cipher.schedule(KEY, T, im.shape), 5), "Permutation": med(lambda: cipher.permute(im, pe), 5), "DNA-XOR layer": med(lambda: cipher.data_path(q, pad, ru), 5), "Plain XOR instead": med(lambda: q ^ pad, 5)})
save("speed.csv", rows)
dump("env.json", dict(python=platform.python_version(), numba=numba.__version__, numpy=np.__version__, macos=platform.mac_ver()[0], cpu=subprocess.getoutput("sysctl -n machdep.cpu.brand_string"), lowpower=subprocess.getoutput("pmset -g | grep lowpower").split()[-1]))
