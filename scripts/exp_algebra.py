"""Exhaustive check of the affinity theorem, plus unit tests."""
from common import *
from dnax import dna, cipher, legacy
import itertools
aff = lambda f: f[0] ^ f[1] ^ f[2] ^ f[3] == 0
lin = lambda f: (f[1] ^ f[0], f[2] ^ f[0])
out = {"permutations_affine": sum(aff(p) for p in itertools.permutations(range(4)))}
for name, op in dict(xor=lambda a, k: a ^ k, add=lambda a, k: (a + k) & 3, sub=lambda a, k: (a - k) & 3).items():
    maps = [tuple(int(dna.INV[j][op(int(dna.RULES[i][x]), k)]) for x in range(4)) for i in range(8) for j in range(8) for k in range(4)]
    out[name] = dict(combinations=len(maps), affine=sum(map(aff, maps)), distinct_maps=len(set(maps)), distinct_linear_parts=len(set(map(lin, maps))), linear_parts=sorted(set(map(lin, maps))))
rng = np.random.default_rng(1)
for s in [(1, 1), (1, 7), (5, 3), (64, 64), (100, 37), (512, 768)]:
    im = rng.integers(0, 256, s, dtype=np.uint8); t, c = cipher.encrypt(KEY, im, NONCE, b"ad")
    assert (cipher.decrypt(KEY, t, c, NONCE, b"ad") == im).all()
for op, ch in [("xor", 0), ("add", 0), ("xor", 1), ("add", 1)]:
    L = legacy.Legacy((64, 48), op, ch); im = rng.integers(0, 256, (64, 48), dtype=np.uint8)
    assert (L.decrypt(L.encrypt(im)) == im).all()
assert (legacy.keyless_invert(legacy.keyless_forward(im)) == im).all()
out["roundtrip_tests"] = "pass"; dump("algebra.json", out); print(json.dumps(out))
