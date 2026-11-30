"""DP-histogram distinguishing attack (paper Fig. 7) on CPU. Prints/appends rows in the upstream logs/hist-da.csv format."""
import argparse, itertools, math, os, sys, zlib
from multiprocessing import Pool
import numpy as np
import gpm_cpu as G

HEADER = "num_records,num_bins,beta,gamma,sigma,eps_comp,eps_actual,delta,success_rate,l2,gamma_hue"


def run_one(cfg):
    d, eps, beta, gamma, hue, n, delta, repeat, seed = cfg
    rng = np.random.default_rng([seed, zlib.crc32(f"{d}|{eps}|{beta}|{hue}".encode())])
    sigma = G.get_sigma(eps, delta, 1.0)
    eps_act = G.pancake_eps_lower(1.0, sigma, beta, gamma, delta)
    ok, l2sq = 0, 0.0
    for _ in range(repeat):
        q1, q0 = G.random_histograms(rng, d, n)
        w = G.unit_vector(rng, d)
        s, l2 = G.distinguishing_attack(rng, q0, q1, w, sigma, beta, gamma)
        ok += int(s); l2sq += l2 * l2
    return (f"{n},{d},{beta},{gamma},{sigma},{eps},{eps_act},{delta},{ok / repeat},{math.sqrt(l2sq / repeat)},{hue}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[256, 4096, 65536])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.125, 0.25, 0.5, 1.0])
    ap.add_argument("--betas", type=float, nargs="+", default=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    ap.add_argument("--repeat", type=int, default=1000)
    ap.add_argument("--records", type=int, default=1_000_000)
    ap.add_argument("--delta", type=float, default=1e-10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfgs = []
    for d in a.dims:
        sq = int(math.sqrt(d))
        for eps, beta in itertools.product(a.eps, a.betas):
            for f, base, tag in [(2, sq, "2\\sqrt{d}"), (20, sq, "20\\sqrt{d}"), (2, d, "2d"), (20, d, "20d")]:
                cfgs.append((d, eps, beta, float(f * base), tag, a.records, a.delta, a.repeat, a.seed))
    with open(a.out, "w") as fh:
        fh.write(HEADER + "\n")
        with Pool(a.procs) as p:
            for row in p.imap(run_one, cfgs):
                fh.write(row + "\n"); fh.flush()
                print(row, file=sys.stderr)
