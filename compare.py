"""Compare a reproduction run against the authors' committed logs and (optionally) draw a Fig. 7-style plot."""
import argparse, math
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--repro", required=True, help="dir with hist-da.csv and l2.csv from this package")
ap.add_argument("--upstream", required=True, help="dir with the authors' logs/ (hist-da.csv, l2.csv)")
ap.add_argument("--plot", help="output PNG for a Fig. 7-style plot")
a = ap.parse_args()

key = ["num_bins", "beta", "gamma", "eps_comp"]
mine = pd.read_csv(f"{a.repro}/hist-da.csv"); theirs = pd.read_csv(f"{a.upstream}/hist-da.csv")
m = mine.merge(theirs, on=key, suffixes=("_me", "_up"))
n = 1000  # both runs use 1000 repeats
m["diff"] = m.success_rate_me - m.success_rate_up
p = (m.success_rate_me + m.success_rate_up) / 2
se = np.sqrt(2 * np.maximum(p * (1 - p), 1e-12) / n)   # s.e. of a difference of two independent binomial proportions
m["z"] = m["diff"] / se
print(f"[Fig 7 / DP-hist attack] configs matched: {len(m)} / {len(theirs)}")
print(f"  mean |diff| in success rate: {m['diff'].abs().mean():.4f}   max |diff|: {m['diff'].abs().max():.3f}")
print(f"  configs within 2 s.e.: {(m.z.abs() <= 2).mean():.1%}   within 3 s.e.: {(m.z.abs() <= 3).mean():.1%}")
print(f"  eps_actual identical to 6 digits: {np.allclose(m.eps_actual_me, m.eps_actual_up, rtol=1e-6, equal_nan=True)}")
for thr in (1e-3, 1e-1):
    for g in ("2\\sqrt{d}",):
        sub = m[(m.beta == thr) & (m.gamma_hue_me == g)]
        print(f"  beta={thr:g}, gamma={g}: mine mean {sub.success_rate_me.mean():.3f} vs authors {sub.success_rate_up.mean():.3f}")
low = m[m.beta <= 1e-3]
print(f"  beta <= 1e-3: min success (mine) {low.success_rate_me.min():.3f}, (authors) {low.success_rate_up.min():.3f}")

l2m = pd.read_csv(f"{a.repro}/l2.csv"); l2u = pd.read_csv(f"{a.upstream}/l2.csv")
t = l2m.merge(l2u, on=["dim", "eps"], suffixes=("_me", "_up"))
t["gm_rel"] = (t.gm_me - t.expect_me).abs() / t.expect_me
t["gpm_rel"] = (t.gpm_me - t.expect_me).abs() / t.expect_me
print("[Table 4 / l2 error]")
print(t[["dim", "eps", "expect_me", "gm_me", "gpm_me", "gm_up", "gpm_up"]].round({"expect_me": 1, "gm_me": 1, "gpm_me": 1, "gm_up": 1, "gpm_up": 1}).to_string(index=False))
print(f"  max relative gap, GM vs expected: {t.gm_rel.max():.3%}; GPM vs expected: {t.gpm_rel.max():.3%}")

if a.plot:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dims = sorted(mine.num_bins.unique()); epss = sorted(mine.eps_comp.unique())
    fig, ax = plt.subplots(len(dims), len(epss), figsize=(13, 6.2), sharex=True, sharey=True)
    for i, d in enumerate(dims):
        for j, e in enumerate(epss):
            for hue, c in zip(["2\\sqrt{d}", "20\\sqrt{d}", "2d", "20d"], ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
                s = mine[(mine.num_bins == d) & (mine.eps_comp == e) & (mine.gamma_hue == hue)].sort_values("beta")
                ax[i, j].plot(s.beta, s.success_rate, color=c, label=f"$\\gamma={hue}$")
            ax[i, j].set_xscale("log"); ax[i, j].grid(alpha=.3)
            if i == 0: ax[i, j].set_title(f"$\\epsilon^*={e}$")
            if j == 0: ax[i, j].set_ylabel(f"$d={d}$\nsuccess rate")
            if i == len(dims) - 1: ax[i, j].set_xlabel(r"$\beta$")
    ax[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Reproduction (CPU port): distinguishing-attack success on DP-histograms")
    fig.tight_layout(); fig.savefig(a.plot, dpi=150)
