"""Encryption time in interleaved rounds, so slow drift in clock speed or background load hits all schemes alike.
Each round times every scheme and size once (small sizes: median of 3 after a warm-up call).
usage: exp_speed_rounds.py [rounds=12]; then combine_speed.py takes medians and quartiles over rounds."""
from common import *
import sys, time, numba, platform, subprocess
from dnax import cipher, legacy
from cryptography.hazmat.primitives.ciphers.aead import AESSIV, AESGCM, ChaCha20Poly1305
N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
SZ = (512, 1024, 2048, 4096, 8192); IM = {n: large(n) for n in SZ}; ENC = {n: cipher.encrypt(KEY, IM[n], NONCE) for n in SZ}
def tm(f, n):
    if n <= 2048: f()
    t = []
    for _ in range(3 if n <= 2048 else 1): a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
    return float(np.median(t)) * 1e3
def jobs(n):
    im = IM[n]; b = memoryview(im).cast("B"); t, c = ENC[n]
    for th in (1, 4):
        s = f"{th} thread{'s'[:th > 1]}"
        yield f"DNAX-SIV encrypt, {s}", th, lambda: cipher.encrypt(KEY, im, NONCE)
        yield f"DNAX-SIV decrypt, {s}", th, lambda: cipher.decrypt(KEY, t, c, NONCE)
    yield "AES-256-GCM", 1, lambda: AESGCM(KEY).encrypt(NONCE, b, None)
    yield "ChaCha20-Poly1305", 1, lambda: ChaCha20Poly1305(KEY).encrypt(NONCE, b, None)
    yield "AES-SIV", 1, lambda: AESSIV(KEY * 2).encrypt(b, [NONCE])
    if n <= 2048: yield "DNA-XOR, chaotic keystream", 1, lambda: legacy.Legacy(im.shape).encrypt(im)
rows, stages = [], []
im = IM[4096]; T = cipher.synthetic_iv(KEY, im, NONCE, b""); numba.set_num_threads(1)
pad, ru, pe = cipher.schedule(KEY, T, im.shape); q = cipher.permute(im, pe); cipher.data_path(q, pad, ru)
ST = {"Synthetic IV (HMAC-SHA-256)": lambda: cipher.synthetic_iv(KEY, im, NONCE, b""), "Key schedule (ChaCha20)": lambda: cipher.schedule(KEY, T, im.shape), "Permutation": lambda: cipher.permute(im, pe), "DNA-XOR layer": lambda: cipher.data_path(q, pad, ru), "Plain XOR instead": lambda: q ^ pad}
legacy.Legacy((512, 512)).encrypt(IM[512])
for r in range(N):
    for n in SZ:
        for name, th, f in jobs(n):
            if n <= 2048 and "chaotic" in name:  # slow: one call, already compiled
                a = time.perf_counter(); f(); ms = (time.perf_counter() - a) * 1e3
            else: numba.set_num_threads(th); ms = tm(f, n)
            rows.append(dict(round=r, size=n, scheme=name, ms=ms))
    numba.set_num_threads(1)
    for k, f in ST.items(): stages.append(dict(round=r, stage=k, ms=tm(f, 4096)))
save("speed_rounds.csv", rows); save("speed_stage_rounds.csv", stages)
dump("env.json", dict(python=platform.python_version(), numba=numba.__version__, numpy=np.__version__, macos=platform.mac_ver()[0], cpu=subprocess.getoutput("sysctl -n machdep.cpu.brand_string"), lowpower=subprocess.getoutput("pmset -g | grep lowpower").split()[-1]))
