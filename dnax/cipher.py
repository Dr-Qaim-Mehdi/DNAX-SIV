"""DNAX-SIV: nonce-misuse-resistant authenticated encryption of 8-bit images with a DNA-XOR data path."""
import hmac, hashlib, struct
import numpy as np
from numba import njit, prange
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from .dna import ENC8, DEC8

VERSION = b"DNAX-SIV-v1"
B = 64

class AuthenticationError(Exception):
    pass

def prf(key, *parts):
    h = hmac.new(key, digestmod=hashlib.sha256)
    for p in parts:
        h.update(p)
    return h.digest()

def chacha(key, domain, n):
    nonce = struct.pack("<QQ", 0, domain)
    return np.frombuffer(Cipher(algorithms.ChaCha20(key, nonce), None).encryptor().update(bytes(n)), np.uint8)

def synthetic_iv(key, img, nonce, ad):
    check_shape(*img.shape)
    if len(nonce) >= 1 << 32 or len(ad) >= 1 << 32:
        raise ValueError("nonce and associated data must be shorter than 2^32 bytes")
    head = VERSION + struct.pack("<IIII", *img.shape, len(nonce), len(ad)) + nonce + ad
    return prf(prf(key, b"mac"), head, memoryview(np.ascontiguousarray(img)))[:16]

MAX_PIXELS = 1 << 38      # 2^32 ChaCha20 blocks of 64 bytes per stream (32-bit block counter)

def check_shape(H, W):
    """Admissible shapes: 1 <= H, W < 2^32 (32-bit length fields) and HW <= 2^38 (one ChaCha20 counter range)."""
    if not (1 <= H < 1 << 32 and 1 <= W < 1 << 32 and H * W <= MAX_PIXELS):
        raise ValueError(f"image shape {H}x{W} is outside the admissible range; split the image")

def schedule(key, tag, shape, use_dna=True):
    H, W = shape
    check_shape(H, W)
    km = prf(prf(key, b"derive"), tag)
    pad = chacha(km, 0, H * W).reshape(H, W)
    rules = chacha(km, 1, H * W).reshape(H, W) if use_dna else None
    w = chacha(km, 2, 8 * 4 * (H + W)).view("<u8")
    perm, o = [], 0
    for _ in range(2):
        rho = np.argsort(w[o:o + H], kind="stable").astype(np.int64); o += H
        u = (w[o:o + W] % H).astype(np.int64); o += W
        gam = np.argsort(w[o:o + W], kind="stable").astype(np.int64); o += W
        v = (w[o:o + H] % W).astype(np.int64); o += H
        perm.append((rho, u, gam, v))
    return pad, rules, perm

@njit(parallel=True, cache=True)
def _round_fwd(x, rho, u, gam, v):
    H, W = x.shape
    a = np.empty_like(x); b = np.empty_like(x)
    for q in prange((W + B - 1) // B):          # column blocks keep the working set inside the cache
        lo, hi = q * B, min(W, (q + 1) * B)
        for i in range(H):
            r = rho[i]
            for j in range(lo, hi):
                s = r + u[j]
                if s >= H: s -= H
                a[i, j] = x[s, j]
    for i in prange(H):
        t = v[i]
        for j in range(W):
            s = gam[j] + t
            if s >= W: s -= W
            b[i, j] = a[i, s]
    return b

@njit(parallel=True, cache=True)
def _round_inv(b, irho, u, gam, v):
    H, W = b.shape
    a = np.empty_like(b); x = np.empty_like(b)
    for i in prange(H):
        t = v[i]
        for j in range(W):
            s = gam[j] + t
            if s >= W: s -= W
            a[i, s] = b[i, j]
    for q in prange((W + B - 1) // B):          # x[r,j] = a[irho[(r-u[j]) mod H], j]
        lo, hi = q * B, min(W, (q + 1) * B)
        for r in range(H):
            for j in range(lo, hi):
                s = r - u[j]
                if s < 0: s += H
                x[r, j] = a[irho[s], j]
    return x

def permute(x, perm):
    for rho, u, gam, v in perm:
        x = _round_fwd(x, rho, u, gam, v)
    return x

def unpermute(x, perm):
    for rho, u, gam, v in reversed(perm):
        x = _round_inv(x, np.argsort(rho), u, gam, v)
    return x

@njit(parallel=True, cache=True)
def _dna(x, pad, rules, enc, dec, inverse):
    H, W = x.shape
    out = np.empty_like(x)
    for i in prange(H):
        for j in range(W):
            r = rules[i, j]
            a = r & 7; b = (r >> 3) & 7
            if inverse: a, b = b, a
            out[i, j] = dec[b, enc[a, x[i, j]] ^ pad[i, j]]
    return out

def data_path(x, pad, rules, inverse=False):
    return x ^ pad if rules is None else _dna(x, pad, rules, ENC8, DEC8, inverse)

def encrypt(key, img, nonce, ad=b"", use_dna=True, use_perm=True, use_siv=True):
    """Returns (tag, cipher image). The three switches exist only for the ablation study."""
    tag = synthetic_iv(key, img, nonce, ad)
    iv = tag if use_siv else nonce.ljust(16, b"\0")
    pad, rules, perm = schedule(key, iv, img.shape, use_dna)
    return tag, data_path(permute(img, perm) if use_perm else img, pad, rules)

def salvage(key, tag, c, use_dna=True, use_perm=True):
    """Decrypt WITHOUT verification: best-effort recovery of a damaged cipher image."""
    pad, rules, perm = schedule(key, tag, c.shape, use_dna)
    x = data_path(c, pad, rules, True)
    return unpermute(x, perm) if use_perm else x

def decrypt(key, tag, c, nonce, ad=b""):
    p = salvage(key, tag, c)
    if not hmac.compare_digest(tag, synthetic_iv(key, p, nonce, ad)):
        raise AuthenticationError("image rejected")
    return p
