"""NIST SP 800-22: 100 sequences of 10^6 bits. usage: exp_nist.py kodak|black"""
from common import *
import warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
from dnax import cipher, nist
N = 100; SRC = sys.argv[1]
def stream():
    ims = list(kodak().values()) if SRC == "kodak" else [np.zeros((512, 768), np.uint8)]; buf = b""; i = 0
    while len(buf) < N * 125000:
        buf += cipher.encrypt(KEY, ims[i % len(ims)], b"nist" + SRC[:1].encode() + i.to_bytes(4, "big"))[1].tobytes(); i += 1
    return np.unpackbits(np.frombuffer(buf[:N * 125000], np.uint8)).reshape(N, 1000000)
if __name__ == "__main__":
    s = stream()
    with ProcessPoolExecutor(4) as ex: r = list(ex.map(nist.run_all, s))
    out = nist.summarize(r); print(out[:3]); save(f"nist_{SRC}.csv", out)
