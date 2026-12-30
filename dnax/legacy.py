"""Fixed-keystream DNA image ciphers (the class analysed in the paper), the structural attack, and the keyless
two-level XOR transform of Ismaiel et al. (2026), re-implemented from its published description."""
import numpy as np
from numba import njit
from .dna import ENC8, DEC8, base_add

@njit(cache=True)
def _pwlcm(x, p, n, burn=500):
    out = np.empty(n)
    for i in range(-burn, n):
        y = x if x < 0.5 else 1.0 - x
        x = y / p if y < p else (y - p) / (0.5 - p)
        if x <= 0.0 or x >= 1.0: x = 0.3141592653589793
        if i >= 0: out[i] = x
    return out

class Legacy:
    """permute -> encode(rule i) -> DNA op with key strand -> decode(rule j) [-> two XOR-chaining passes]"""
    def __init__(self, shape, op="xor", chain=False, key=(0.3712, 0.2391, 0.6123, 0.1877, 0.4411, 0.3172)):
        n = shape[0] * shape[1]; self.shape, self.op, self.chain = shape, op, chain
        self.perm = np.argsort(_pwlcm(key[0], key[1], n), kind="stable")
        self.k = (_pwlcm(key[2], key[3], n) * 1e10 % 256).astype(np.uint8)
        r = (_pwlcm(key[4], key[5], n) * 1e10 % 64).astype(np.uint8)
        self.i, self.j = r & 7, r >> 3
    def encrypt(self, img):
        s = ENC8[self.i, img.ravel()[self.perm]]
        s = s ^ self.k if self.op == "xor" else base_add(s, self.k)
        c = DEC8[self.j, s]
        if self.chain:
            c = np.bitwise_xor.accumulate(c)
            c = np.bitwise_xor.accumulate(c[::-1])[::-1]
        return c.reshape(self.shape)
    def decrypt(self, c):
        c = unchain(c) if self.chain else c.ravel()
        s = ENC8[self.j, c]
        s = s ^ self.k if self.op == "xor" else base_add(s, base_add(self.k ^ 0xFF, np.uint8(0x55)))
        out = np.empty(c.size, np.uint8); out[self.perm] = DEC8[self.i, s]
        return out.reshape(self.shape)

def unchain(c):
    c = c.ravel()
    c = np.concatenate([c[:-1] ^ c[1:], c[-1:]])
    return np.concatenate([c[:1], c[1:] ^ c[:-1]])

class Attack:
    """Chosen-plaintext attack. Uses only the encryption oracle; 3 probe images + ceil(log256(HW)) index images."""
    def __init__(self, oracle, shape, chain):
        n = shape[0] * shape[1]; self.shape, self.chain = shape, chain
        q = lambda im: (unchain(oracle(im)) if chain else oracle(im).ravel())
        g0, g1, g2 = (q(np.full(shape, v, np.uint8)) for v in (0x00, 0x55, 0xAA))
        self.queries = 3
        self.g0, self.a, self.b = g0, g0 ^ g1, g0 ^ g2          # g(x) = g0 + x0*a + x1*b on every base
        # inverse of the 2x2 matrix [a b] per base: x0 = 1 iff y in {a, a^b}
        idx = np.arange(n, dtype=np.int64); pos = np.zeros(n, np.int64)
        for t in range(max(1, -(-int(n - 1).bit_length() // 8))):
            pos |= self._inv(q((idx >> 8 * t & 255).astype(np.uint8).reshape(shape))).astype(np.int64) << 8 * t
            self.queries += 1
        self.pos = pos
    def _inv(self, c):
        y = c ^ self.g0; m = 0x55
        a0, a1, b0, b1 = self.a & m, self.a >> 1 & m, self.b & m, self.b >> 1 & m
        y0, y1 = y & m, y >> 1 & m                               # det = 1 over GF(2) for a bijection
        return ((b1 & y0) ^ (b0 & y1)) | ((a1 & y0) ^ (a0 & y1)) << 1
    def decrypt(self, c):
        x = self._inv(unchain(c) if self.chain else c.ravel())
        out = np.empty(x.size, np.uint8); out[self.pos] = x
        return out.reshape(self.shape)

def _swap8(m):
    W = m.shape[1] // 2; o = m.copy(); n = m.shape[0] // 8 * 8
    L, R = m[:n, :W][:, ::-1].reshape(-1, 8, W), m[:n, W:][:, ::-1].reshape(-1, 8, W)
    o[:n, :W] = R[:, ::-1].reshape(n, W); o[:n, W:] = L[:, ::-1].reshape(n, W)
    return o

def keyless_forward(img):
    h = img.shape[1] // 2; A, B = img[0::2], img[1::2]; out = np.empty_like(img)
    x = A ^ B; mix = np.where(np.arange(img.shape[1]) < h, A, B)
    mix[1::2] = np.where(np.arange(img.shape[1]) < h, B, A)[1::2]
    out[0::2], out[1::2] = x ^ mix, x
    return _swap8(out)

def keyless_invert(c):
    """No key is needed: the transform is a public linear bijection."""
    m = _swap8(c); h = c.shape[1] // 2; x = m[1::2]; mix = m[0::2] ^ x
    first = np.arange(c.shape[1]) < h; isA = np.broadcast_to(first, x.shape).copy(); isA[1::2] = ~isA[1::2]
    out = np.empty_like(c); out[0::2] = np.where(isA, mix, mix ^ x); out[1::2] = out[0::2] ^ x
    return out
