"""l2 error of GM vs GPM on DP-histograms (paper Table 4). Output format matches upstream logs/l2.csv."""
import argparse, math, sys
import numpy as np
import gpm_cpu as G

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[256, 4096, 65536])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.125, 0.25, 0.5, 1.0])
    ap.add_argument("--beta", type=float, default=1e-4)
    ap.add_argument("--repeat", type=int, default=1000)
    ap.add_argument("--records", type=int, default=1_000_000)
    ap.add_argument("--delta", type=float, default=1e-10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.out, "w") as fh:
        fh.write("dim,beta,gamma,sigma,eps,delta,expect,gm,gpm\n")
        for d in a.dims:
            gamma = 2 * math.sqrt(d)
            for eps in a.eps:
                rng = np.random.default_rng([a.seed, d, int(eps * 1000)])
                sigma = G.get_sigma(eps, a.delta, 1.0)
                gm2 = gp2 = 0.0
                for _ in range(a.repeat):
                    h, _ = G.random_histograms(rng, d, a.records)
                    w = G.unit_vector(rng, d)
                    gm2 += np.sum((G.gm(rng, h, sigma) - h) ** 2)
                    gp2 += np.sum((G.gpm(rng, h, w, sigma, a.beta, gamma) - h) ** 2)
                row = f"{d},{a.beta},{gamma},{sigma},{eps},{a.delta},{sigma * math.sqrt(d)},{math.sqrt(gm2 / a.repeat)},{math.sqrt(gp2 / a.repeat)}"
                fh.write(row + "\n"); fh.flush(); print(row, file=sys.stderr)
