from common import *
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from dnax import cipher
F = ROOT / "figures"; INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"; BL, OR, AQ = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "Arial", "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#bbbbbb", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True, "savefig.dpi": 300, "legend.frameon": False})
def out(f, n): f.savefig(F / f"{n}.png", bbox_inches="tight", pad_inches=.04); plt.close(f)
def show(ax, im, t):
    ax.imshow(im, cmap="gray", vmin=0, vmax=255, interpolation="nearest"); ax.set_axis_off(); ax.set_title(t, fontsize=8.5, color=INK, pad=4)
# 1 architecture
f, ax = plt.subplots(figsize=(7.1, 2.75)); ax.set_xlim(0, 142); ax.set_ylim(0, 55); ax.axis("off")
def box(x, y, w, h, t, c="#ffffff", e=INK2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc=c, ec=e, lw=1)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.8, linespacing=1.35)
def arr(a, b): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1, shrinkA=0, shrinkB=0))
L = "#e3effc"; O = "#fdeadf"
box(0, 8, 18, 12, "Plain image\n$P$ ($H$ × $W$)"); box(27, 8, 26, 12, "Keyed permutation\n$Q = P \\circ \\pi$", L); box(61, 8, 20, 12, "DNA encode\nrule $r$", L); box(89, 8, 14, 12, "DNA-XOR", L); box(111, 8, 14, 12, "Decode\nrule $s$", L); 
for a, b in ((18, 27), (53, 61), (81, 89), (103, 111)): arr((a, 14), (b, 14))
arr((125, 14), (131, 14)); ax.text(132, 14, "Cipher\nimage $C$", va="center", fontsize=7.8)
box(0, 38, 26, 12, "HMAC-SHA-256\n($N$, $A$, size, $P$)", O); box(40, 38, 24, 12, "Per-image key\n$K_T$ = PRF($K_d$, $T$)", O); box(76, 38, 40, 12, "ChaCha20 streams\n(permutation, rules, pad)", O)
arr((9, 20), (9, 38)); arr((26, 44), (40, 44)); arr((64, 44), (76, 44)); ax.text(34, 45.6, "$T$", fontsize=8.5)
ax.plot([33, 33, 131], [44, 53.5, 53.5], color=INK2, lw=1); arr((130, 53.5), (131, 53.5)); ax.text(132, 53.5, "$N$, $T$", va="center", fontsize=7.8)
for x, t in ((80, "$\\pi$"), (92, "$r$, $s$"), (106, "$\\kappa$")): pass
ax.plot([80, 80, 40], [38, 31, 31], color=INK2, lw=1); arr((40, 31), (40, 20)); ax.text(58, 32.2, "$\\pi$", fontsize=9)
ax.plot([86, 86, 71], [38, 27, 27], color=INK2, lw=1); arr((71, 27), (71, 20)); ax.text(77, 28.2, "$r$", fontsize=9)
arr((96, 38), (96, 20)); ax.text(97, 28.2, "$\\kappa$", fontsize=9)
ax.plot([110, 110, 118], [38, 27, 27], color=INK2, lw=1); arr((118, 27), (118, 20)); ax.text(113.5, 28.2, "$s$", fontsize=9)
ax.text(76, 1.5, "Data path: affine for fixed streams (Section 3)", ha="center", fontsize=7.5, color=INK2)
out(f, "fig1")
# 2 attack
z = np.load(RES / "attack_visual.npz"); f, a = plt.subplots(1, 5, figsize=(7.1, 1.35)); f.subplots_adjust(wspace=.05)
for x, k, t in zip(a, ("plain", "legacy_c", "legacy_r", "ours_c", "ours_r"), ("(a) Plain", "(b) DNA-XOR cipher", "(c) Attack on (b)", "(d) DNAX-SIV cipher", "(e) Attack on (d)")): show(x, z[k], t)
out(f, "fig2")
# 3 histogram + scatter
im = kodak()["kodim23"]; c = cipher.encrypt(KEY, im, NONCE)[1]; f, a = plt.subplots(1, 4, figsize=(7.1, 1.75)); f.subplots_adjust(wspace=.5)
for x, d, t in ((a[0], im, "(a) Plain histogram"), (a[1], c, "(b) Cipher histogram")):
    x.bar(np.arange(256), np.bincount(d.ravel(), minlength=256) / 1e3, width=1, color=BL); x.set_title(t, fontsize=8.5); x.set_xlabel("Gray level"); x.set_ylabel("Pixels (thousand)"); x.set_xticks([0, 128, 255]); x.set_ylim(0)
rng = np.random.default_rng(3); i, j = rng.integers(0, 512, 3000), rng.integers(0, 767, 3000)
for x, d, t in ((a[2], im, "(c) Plain neighbors"), (a[3], c, "(d) Cipher neighbors")):
    x.scatter(d[i, j], d[i, j + 1], s=1.2, color=BL, lw=0); x.set_title(t, fontsize=8.5); x.set_xlabel("Pixel ($i$, $j$)"); x.set_ylabel("Pixel ($i$, $j$+1)"); x.set_xticks([0, 128, 255]); x.set_yticks([0, 128, 255])
out(f, "fig3")
# 4 damage visuals
f, a = plt.subplots(2, 4, figsize=(7.1, 2.75)); f.subplots_adjust(wspace=.05, hspace=.2)
for r, (k, nm) in enumerate((("crop", "25% of cipher lost"), ("salt-pepper", "10% salt-and-pepper"))):
    g = {s: np.load(RES / f"robust_{k}_{s}.npz") for s in ("DNAX-SIV", "without", "chained")}
    for x, d, t in zip(a[r], (g["DNAX-SIV"]["c"], g["DNAX-SIV"]["raw"], g["DNAX-SIV"]["rep"], g["without" if r == 0 else "chained"]["rep"]), (nm, "Salvaged", "Salvaged + repaired", "No permutation" if r == 0 else "Chained DNA cipher")): show(x, d, f"({'abcdefgh'[r * 4 + list(a[r]).index(x)]}) {t}")
out(f, "fig4")
# 5 robustness curves
R = pd.concat([pd.read_csv(RES / "robust.csv"), pd.read_csv(RES / "robust_baseline.csv")]); f, a = plt.subplots(1, 3, figsize=(7.1, 2.05), sharey=True); f.subplots_adjust(wspace=.12)
for x, k, sc, xl, t in ((a[0], "crop", 100, "Cropped area (%)", "(a) Contiguous loss"), (a[1], "salt-pepper", 100, "Corrupted pixels (%)", "(b) Impulse noise"), (a[2], "bit-error", 1, "Bit-error rate", "(c) Random bit errors")):
    for s, col, m, ls, lab in (("DNAX-SIV", BL, "o", "-", "DNAX-SIV"), ("chained DNA cipher", OR, "s", "--", "Chained DNA cipher"), ("without permutation", AQ, "^", ":", "DNAX-SIV without permutation"), ("stream cipher + permutation", INK, None, (0, (1.5, 2.5)), "Stream cipher + permutation")):
        q = R[(R.damage == k) & (R.scheme == s)].groupby("level").psnr.mean(); x.plot(q.index * sc, q.values, linestyle=ls, marker=m, color=col, lw=1.8, ms=5, label=lab, markeredgecolor="white", markeredgewidth=.6)
    x.set_title(t, fontsize=8.5); x.set_xlabel(xl)
    if k == "bit-error": x.set_xscale("log")
a[0].set_ylabel("PSNR after repair (dB)"); f.legend(*a[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(.5, 1.1), fontsize=8, labelcolor=INK)
out(f, "fig5")
# 6 speed
S = pd.read_csv(RES / "speed.csv"); f, (x, y) = plt.subplots(1, 2, figsize=(7.1, 2.35), gridspec_kw=dict(width_ratios=[1.25, 1])); f.subplots_adjust(wspace=1.1)
for s, col, m, lab, dy in (("DNA-XOR, chaotic keystream", OR, "s", "DNA-XOR, chaotic", 0), ("DNAX-SIV encrypt, 4 threads", BL, "o", "DNAX-SIV, 4 threads", 0), ("AES-SIV", AQ, "^", "AES-SIV", 0), ("AES-256-GCM", "#6a4ce2", "D", "AES-256-GCM", 0)):
    q = S[S.scheme == s]; x.plot(q["size"], q.ms, "-", marker=m, color=col, lw=1.8, ms=5, markeredgecolor="white", markeredgewidth=.6); x.text(q["size"].iloc[-1] * 1.15, q.ms.iloc[-1], lab, va="center", fontsize=7.8)
x.set_xscale("log", base=2); x.set_yscale("log"); x.set_xticks([512, 1024, 2048, 4096, 8192], ["512", "1024", "2048", "4096", "8192"]); x.set_xlabel("Image side (pixels)"); x.set_ylabel("Encryption time (ms)"); x.set_title("(a) Time against image size", fontsize=8.5)
st = json.loads((RES / "speed_stages.json").read_text()); st.pop("Plain XOR instead"); lb = ["Synthetic IV", "Key streams", "Permutation", "DNA-XOR"]; y.barh(lb[::-1], list(st.values())[::-1], color=BL, height=.55); y.grid(axis="y", visible=False); y.tick_params(axis="y", length=0, labelcolor=INK)
for i, v in enumerate(list(st.values())[::-1]): y.text(v + 3, i, f"{v:.0f}", va="center", fontsize=8)
y.set_xlabel("Time (ms), one thread"); y.set_title("(b) Stages at 4096 × 4096", fontsize=8.5); y.set_xlim(0, max(st.values()) * 1.15)
out(f, "fig6")
fs = [Image.open(F / f"fig{i}.png").convert("RGB") for i in range(1, 7)]; w = max(i.width for i in fs)
sh = Image.new("RGB", (w, sum(i.height + 40 for i in fs)), "white"); o = 0
for i in fs: sh.paste(i, (0, o)); o += i.height + 40
sh.resize((w * 2 // 3, sh.height * 2 // 3)).save("/private/tmp/claude-501/s/100617751673/scratchpad/sheet.png")
