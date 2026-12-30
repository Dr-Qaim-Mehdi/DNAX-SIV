import sys, pathlib, csv, json, hashlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
import numpy as np
from PIL import Image
KEY = hashlib.sha256(b"DNAX-SIV experiment key").digest(); NONCE = bytes(range(12))
def kodak():
    return {p.stem: np.array(Image.open(p).convert("L")) for p in sorted((ROOT / "data/kodak").glob("*.png"))}
def large(n):
    k = [v if v.shape == (512, 768) else np.rot90(v) for v in kodak().values()]
    m = np.block([[k[r * 4 + c] for c in range(4)] for r in range(6)])
    return np.ascontiguousarray(np.tile(m, (n // m.shape[0] + 1, n // m.shape[1] + 1))[:n, :n])
def save(name, rows):
    with open(RES / name, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
def dump(name, d): (RES / name).write_text(json.dumps(d, indent=1))
