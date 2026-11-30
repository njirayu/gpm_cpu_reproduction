# CPU reproduction of GPM (Gaussian Pancake Mechanism): DP-histogram results

Minimal reproduction package for *GPM: The Gaussian Pancake Mechanism for Planting Undetectable Backdoors in
Differential Privacy* (Sun and He, SIGMOD 2026). Authors' artifact: https://github.com/jvhs0706/GPM

It reproduces, without a GPU, PyTorch or SageMath:

| Paper item | What it shows | Script |
|---|---|---|
| Fig. 7 | Key-holder distinguishing attack on DP-histograms, success rate vs beta, gamma, d, epsilon* | `hist_da.py` |
| Table 4 | l2 error of the Gaussian mechanism (GM) vs GPM matches sigma*sqrt(d) | `hist_l2.py` |

Not reproduced (need a GPU and hours of compute): Fig. 8 (MNIST DP-SGD), Tables 2-3 (CIFAR-10 DP-SGD), Fig. 9 (timing).

## Run it

```bash
pip install -r requirements.txt     # numpy, scipy, pandas, matplotlib
bash run_all.sh                       # ~10 min on 2 cores; writes results-new/
```

`run_all.sh` runs both experiments with the authors' settings (1,000,000 records, delta = 1e-10, 1000 repeats,
d in {256, 4096, 65536}, epsilon* in {0.125, 0.25, 0.5, 1}, beta in {1e-5..1e-1}, four gamma values), clones the authors'
repo only to read their committed logs, and prints a comparison (`results-new/compare.txt`) plus a Fig. 7-style plot.
Our own output from the run reported in the write-up is in `results/`. Runs are seeded (`--seed 2026`), so a rerun
should give the same numbers on the same library versions.

Tested with Python 3.13.18, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, matplotlib 3.11.2 (the `requirements.txt` minimums are
untested older versions).

## Files

- `gpm_cpu.py`: the core (noise sampler, GM, GPM, attack, theory formulas)
- `hist_da.py`, `hist_l2.py`: the two experiments (CLI output format matches the authors' `logs/*.csv`)
- `compare.py`: compares against the authors' logs
- `results/`: our CSVs, comparison output and plot

## Differences from the authors' code

1. PyTorch on CUDA is replaced by NumPy float64 on CPU.
2. SageMath's exact discrete Gaussian sampler is replaced by rounding a continuous Gaussian. For standard deviation
   s >= 8 the two differ by less than exp(-2 pi^2 s^2), far below float64 resolution. Here s >= 12.8 in every run.
3. `get_sigma` and the Theorem 4.2 lower bound are rewritten from the paper's formulas. Our `eps_actual` values equal
   the authors' logged values to 6 digits in all 240 configurations, which independently checks the formulas.
