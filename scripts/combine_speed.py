"""Summarize exp_speed_rounds.py: medians over all rounds, spread, and speed ratios taken within each round."""
from common import *
import json, pandas as pd
d = pd.read_csv(RES / "speed_rounds.csv"); s = pd.read_csv(RES / "speed_stage_rounds.csv")
g = d.groupby(["size", "scheme"], sort=False).ms
o = g.median().reset_index(); o["MBps"] = o["size"] ** 2 / o.ms / 1e3; o.to_csv(RES / "speed.csv", index=False)
(RES / "speed_stages.json").write_text(json.dumps({k: float(v) for k, v in s.groupby("stage", sort=False).ms.median().items()}, indent=1))
iqr = (100 * (g.quantile(.75) - g.quantile(.25)) / g.median()).drop("DNAX-SIV decrypt, 1 thread", level="scheme")  # rows shown in Table 8
def ratio(n, a, b): p = d[d["size"] == n].pivot(index="round", columns="scheme", values="ms"); return float((p[a] / p[b]).median())
E = "DNAX-SIV encrypt, 4 threads"
out = dict(rounds=int(d["round"].nunique()), iqr_lo=float(iqr.min()), iqr_hi=float(iqr.max()), chaos=ratio(2048, "DNA-XOR, chaotic keystream", E), sivs=ratio(4096, E, "AES-SIV"), gcm=ratio(4096, E, "AES-256-GCM"))
(RES / "speed_summary.json").write_text(json.dumps(out, indent=1)); print(out)
