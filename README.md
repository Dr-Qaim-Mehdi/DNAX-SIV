# DNAX-SIV

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25798373.svg)](https://doi.org/10.5281/zenodo.25798373)

Code, experiment scripts and raw results for the manuscript

> Q. M. Rizvi and N. Palit, *Base-wise DNA coding adds no nonlinearity: algebraic cryptanalysis of DNA-based image ciphers and a secure reference design* (under review).

The paper proves that every invertible operation on one DNA base is affine over GF(2), so DNA-based image ciphers whose keystreams do not depend on the image are affine as a whole and fall to a chosen-plaintext attack with 3 + ⌈log₂₅₆ HW⌉ images. It then gives DNAX-SIV, a reference design that keeps a DNA-XOR layer but takes its security from an HMAC-SHA-256 synthetic IV and ChaCha20 keystreams.

**DNAX-SIV is a research reference design, not a replacement for standard authenticated encryption.** Use AES-GCM, ChaCha20-Poly1305 or AES-SIV in practice.

## Contents

| Folder | What it holds |
|---|---|
| `dnax/` | The cipher (`cipher.py`), DNA rules (`dna.py`), the generic attack and earlier DNA-XOR ciphers (`legacy.py`, `published.py`), image metrics and a NIST SP 800-22 implementation |
| `scripts/` | One script per experiment, plus `make_figures.py` |
| `results/` | The raw results behind every table and figure in the paper |
| `figures/` | The figures |
| `data/kodak/` | The 24 Kodak test images |

## Reproduce

Tested with Python 3.13 and the package versions in `requirements.txt`.

```bash
python3 -m pip install -r requirements.txt
for s in algebra attack stats tamper keysens_large robust robust_baseline ablation published extra_images; do python3 scripts/exp_$s.py; done
python3 scripts/exp_nist.py kodak
python3 scripts/exp_nist.py black
python3 scripts/check_nist.py
python3 scripts/exp_speed_rounds.py && python3 scripts/combine_speed.py
python3 scripts/make_figures.py
```

A rerun overwrites `results/`. Timings depend on the machine; every other result should match. `check_nist.py` checks the NIST implementation against the reference values in SP 800-22. `exp_speed.py` is an earlier timing method whose runs are kept in `results/speed_runs`; the paper does not use them.

## Data

The Kodak images are the widely used Kodak Lossless True Color Image Suite, redistributed here for convenience; they are not covered by this repository's license. The extra test images come from `skimage.data` and are loaded at run time.

## License

The code is released under the MIT License (see `LICENSE`). If you use it, please cite the archived release, https://doi.org/10.5281/zenodo.25798373 (see `CITATION.cff`).
