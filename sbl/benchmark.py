"""Semi-synthetic benchmark (paper, Section 2.6 and Appendix A4): do the models recover a convention of known size
when convention and case mix are confounded?

Real case scores, simulated readers, small ordinal models fitted by maximum likelihood (no images, CPU only).

Ground truth (per draw)
  biopsies  the out-of-fold test biopsies of one trained SBL-Full run (`--run`, written by `sbl.fl.export`), with their
            real centre (A, B, C = the first, second and third of `--centres`) and the run's test score s(x); true
            consensus logit eta_k(x) = s(x) - theta_k (theta = mean over folds of the trained cut-points)
  case mix  A's biopsies are resampled (with replacement, same number) with weights exp(kappa z(x)), z = standardised
            s(x): kappa > 0 makes A's cases more severe; B and C keep their case mix
  readers   P(y_c >= k | x) = sigmoid(eta_k(x) - delta_ck) with delta_A = -Delta (A grades Delta logits higher),
            delta_B = delta_C = 0; every reader grades every biopsy (only some grades are given to a model)
  feature   a model sees f(x) = s(x) + N(0, sigma_f^2), the output of an imperfect network, and the centre
Models: score g(x) = w f(x) [+ b_centre(x)], cumulative-link theta, sum-zero delta_c, all fitted jointly
  centre-aware   (`nested-private`) each centre's grades of its own biopsies, centre term b. These data identify only
                 b_c - delta_c: a tiny equal ridge (1e-6) on b and delta picks the minimum-norm split
  common-score   (`nested-siteblind`) the same grades, no centre term
  SBL            (`anchors`) local grades + every grade of N anchors drawn at random from all centres, centre term
  reference      (`crossed`) every grade of every biopsy, centre term
Measured convention: delta_A - mean(delta_B, delta_C), averaged over the boundaries (truth -Delta); consensus bias:
expected grade of the model's common-scale head minus that of the true consensus, on A's biopsies.

`misspec` replaces the uniform shift of A by conventions outside or at the edge of the model (Appendix A4): opposite
shifts at different boundaries, a steeper or flatter curve, a shift on the more severe half of the cases only,
case-level noise; models nested-private, anchors N = 25 / 100, crossed.

    python -m sbl.benchmark shift   --run runs/par/sbl_full_s7 --slides <manifests>/slides.csv --centres r1 r2 vir \\
        --draws 40 --out results/benchmark_par
    python -m sbl.benchmark misspec --run runs/par/sbl_full_s7 --slides <manifests>/slides.csv --centres r1 r2 vir \\
        --draws 20 --out results/benchmark_misspec_par
"""
from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sbl.models import CumulativeLinkHead

K = 6
DELTAS = [0.0, 0.25, 0.5, 1.0, 1.5]
KAPPAS = [0.0, 0.5, 1.0]
SIGMAS = [0.0, 1.0, 2.0]
NS = [5, 10, 25, 50, 100, 200]
L2_TIE = 1e-6  # only resolves the non-identified directions
SCEN = ["shift", "thresh", "slope15", "slope067", "slope+shift", "local", "noise"]
MS_KAPPAS, MS_SIGMAS, MS_NS = [0.0, 1.0], [0.0, 1.0], [25, 100]


def sig(x):
    return 1 / (1 + np.exp(-x))


def load_run(run: Path, slides: Path, centres: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Test scores, centre index and fold-mean theta of a run of `sbl.fl.export`."""
    folds = sorted(d for d in run.iterdir() if d.name.startswith("fold_"))
    sc = pd.concat([pd.read_csv(d / "test_scores.csv") for d in folds])
    theta = np.mean([json.loads((d / "heads.json").read_text())["theta"] for d in folds], axis=0)
    site = pd.read_csv(slides).set_index("bag_id").loc[sc["bag_id"], "site"].map({c: i for i, c in enumerate(centres)})
    assert site.notna().all()
    return sc["score"].to_numpy(float), site.to_numpy(int), theta.astype(float)


def fit(f, site, rows, readers, y, site_term):
    """rows / readers / y: one entry per grade. Returns w, b (3), head, delta (3, K-1) sum-zero."""
    torch.set_num_threads(1)
    head = CumulativeLinkHead(K)
    head.init_from_labels(np.asarray(y))
    w = torch.ones(1, requires_grad=True)
    b = torch.zeros(3, requires_grad=site_term)
    delta = torch.zeros(3, K - 1, requires_grad=True)
    ft, st = torch.as_tensor(f, dtype=torch.float32), torch.as_tensor(site)
    r_, c_, y_ = torch.as_tensor(rows), torch.as_tensor(readers), torch.as_tensor(y).long()
    params = list(head.parameters()) + [w, delta] + ([b] if site_term else [])
    opt = torch.optim.LBFGS(params, lr=0.5, max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        d = delta - delta.mean(0, keepdim=True)
        g = w * ft + b[st]
        loss = torch.nn.functional.nll_loss(head(g[r_], d[c_]), y_) + L2_TIE * ((d ** 2).sum() + (b ** 2).sum())
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach(), head, (delta - delta.mean(0, keepdim=True)).detach()


def heads_ge(fitres, f, site):
    """P(y >= k) of the consensus head and of the heads of A and B, on every biopsy."""
    w, b, head, d = fitres
    g = w * torch.as_tensor(f, dtype=torch.float32) + b[torch.as_tensor(site)]
    with torch.no_grad():
        th = head.thresholds()
        return [torch.sigmoid(g[:, None] - th[None] - (0 if h is None else d[h][None])).numpy() for h in (None, 0, 1)]


def resample(s, site, kappa, rng):
    z = (s - s.mean()) / s.std()
    ia, io = np.flatnonzero(site == 0), np.flatnonzero(site != 0)
    w = np.exp(kappa * z[ia])
    pick = np.concatenate([rng.choice(ia, len(ia), p=w / w.sum()), io])
    return s[pick], site[pick], z[pick]


def designs(n, site_, ns, rng):
    """Grade designs: (name, N, rows, readers, centre term). An anchor's own-centre grade is not duplicated."""
    own = (np.arange(n), site_)
    yield "nested-private", 0, own[0], own[1], True
    yield "crossed", 0, np.repeat(np.arange(n), 3), np.tile(np.arange(3), n), True
    for N in ns:
        anc = rng.choice(n, N, replace=False)
        rows = np.concatenate([own[0], np.repeat(anc, 3)])
        readers = np.concatenate([own[1], np.tile(np.arange(3), N)])
        dup = np.concatenate([np.zeros(n, bool), np.tile(np.arange(3), N) == site_[np.repeat(anc, 3)]])
        yield "anchors", N, rows[~dup], readers[~dup], True


def shift_cell(job):
    D, kappa, sigma, draw, s, site, theta = job
    rng = np.random.default_rng(hash((D, kappa, sigma, draw)) % 2 ** 32)  # numeric tuple: same hash in every process
    s_, site_, _ = resample(s, site, kappa, rng)
    eta = s_[:, None] - theta[None]
    delta_true = np.zeros((3, K - 1))
    delta_true[0] = -D
    reads = (rng.random((len(s_), 3, 1)) < sig(eta[:, None, :] - delta_true[None])).sum(-1)
    f = s_ + rng.normal(0, sigma, len(s_)) if sigma > 0 else s_.copy()
    n = len(s_)
    tc = sig(eta - delta_true.mean(0)[None])
    tA, tB = sig(eta - delta_true[0][None]), sig(eta - delta_true[1][None])
    meta = {"Delta": D, "kappa": kappa, "sigma_f": sigma, "draw": draw,
            "A mean GG true cons": tc.sum(1)[site_ == 0].mean(), "BC mean GG true cons": tc.sum(1)[site_ != 0].mean()}
    out = []
    order = list(designs(n, site_, NS, rng))
    order.insert(1, ("nested-siteblind", 0, order[0][2], order[0][3], False))
    for name, N, rows, readers, site_term in order:
        fr = fit(f, site_, rows, readers, reads[rows, readers], site_term)
        cons, hA, hB = heads_ge(fr, f, site_)
        d, b = fr[3], fr[1]
        a = site_ == 0
        out.append({**meta, "learner": name, "N": N, "contrast": float((d[0] - (d[1] + d[2]) / 2).mean()),
                    "true contrast": float(-D),
                    "share GG": (hA.sum(1) - hB.sum(1)).mean() / (tA.sum(1) - tB.sum(1)).mean() if D else np.nan,
                    "cons bias A": (cons.sum(1) - tc.sum(1))[a].mean(),
                    "cons bias BC": (cons.sum(1) - tc.sum(1))[~a].mean(),
                    "b A - mean b BC": float(b[0] - (b[1] + b[2]) / 2)})
    return out


def misspec_logits(scen, eta, z, rng):
    """(n, 3, K-1) reader logits; A deviates, B and C read with the shared cut-points."""
    L = np.repeat(eta[:, None, :], 3, axis=1)
    L[:, 0] = {"shift": lambda: eta + 1.0,
               "thresh": lambda: eta - np.array([-1.0, -1.0, 0.0, 1.0, 1.0])[None],
               "slope15": lambda: 1.5 * eta,
               "slope067": lambda: 0.67 * eta,
               "slope+shift": lambda: 1.5 * eta + 1.0,
               "local": lambda: eta + 1.0 * (z > 0)[:, None],
               "noise": lambda: eta + rng.normal(0, 1.0, (len(eta), 1))}[scen]()
    return L


def misspec_cell(job):
    scen, kappa, sigma, draw, s, site, theta = job
    rng = np.random.default_rng(hash((SCEN.index(scen), kappa, sigma, draw)) % 2 ** 32)
    s_, site_, z_ = resample(s, site, kappa, rng)
    eta = s_[:, None] - theta[None]
    L = misspec_logits(scen, eta, z_, rng)
    reads = (rng.random((len(s_), 3, 1)) < sig(L)).sum(-1)
    f = s_ + rng.normal(0, sigma, len(s_)) if sigma > 0 else s_.copy()
    tc, tA, tB = sig(L.mean(1)).sum(1), sig(L[:, 0]).sum(1), sig(L[:, 1]).sum(1)
    a = site_ == 0
    out = []
    for name, N, rows, readers, site_term in designs(len(s_), site_, MS_NS, rng):
        cons, hA, hB = (h.sum(1) for h in heads_ge(fit(f, site_, rows, readers, reads[rows, readers], site_term),
                                                    f, site_))
        out.append({"scenario": scen, "kappa": kappa, "sigma_f": sigma, "draw": draw,
                    "learner": f"anchors-{N}" if N else name, "N": N,
                    "cons bias A": (cons - tc)[a].mean(), "cons bias BC": (cons - tc)[~a].mean(),
                    "cons MAE": np.abs(cons - tc).mean(), "A-B learned": (hA - hB).mean(), "A-B true": (tA - tB).mean(),
                    "A-B err": np.abs((hA - hB) - (tA - tB)).mean()})
    return out


def summarise_shift(df: pd.DataFrame) -> str:
    df = df.copy()
    df["contrast err"] = df["contrast"] - df["true contrast"]
    df["recovered"] = df["contrast"] / df["true contrast"].where(df["true contrast"] != 0)
    g = df.groupby(["sigma_f", "Delta", "kappa", "learner", "N"])
    t = g.agg(recovered=("recovered", "mean"), measured=("contrast", "mean"), share_GG=("share GG", "mean"),
              mean_err=("contrast err", "mean"), rmse=("contrast err", lambda x: np.sqrt(np.mean(x ** 2))),
              bias_A=("cons bias A", "mean"), bias_BC=("cons bias BC", "mean")).round(3)
    return ("Means over draws. measured = delta_A - mean(delta_B, delta_C) in logits (sign: negative = A grades higher;"
            " truth -Delta); recovered = measured / truth; bias_A / bias_BC = learned - true consensus expected grade"
            " (GG) on A's / B and C's biopsies.\n" + t.to_string())


def summarise_misspec(df: pd.DataFrame) -> str:
    df = df.copy()
    df["A-B share"] = df["A-B learned"] / df["A-B true"].where(df["A-B true"].abs() > 0.05)
    order = ["nested-private", "anchors-25", "anchors-100", "crossed"]
    t = df.groupby(["scenario", "sigma_f", "kappa", "learner"])[
        ["cons bias A", "cons bias BC", "cons MAE", "A-B learned", "A-B true", "A-B share", "A-B err"]].mean().round(3)
    t = t.reindex(pd.MultiIndex.from_product([SCEN, MS_SIGMAS, MS_KAPPAS, order], names=t.index.names))
    s2 = df.groupby(["scenario", "learner"])[["cons bias A", "cons MAE", "A-B err"]].mean().unstack("learner")
    return ("Means over draws (expected grade, GG).\n" + t.to_string() + "\n\nSummary over sigma_f and kappa:\n"
            + s2.reindex(SCEN).round(3).to_string())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=["shift", "misspec"])
    p.add_argument("--run", type=Path, required=True, help="An SBL-Full run (seed 7 in the paper).")
    p.add_argument("--slides", type=Path, required=True)
    p.add_argument("--centres", nargs=3, required=True, help="A (the shifted centre), B, C.")
    p.add_argument("--draws", type=int, default=40)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True, help="Output prefix.")
    args = p.parse_args()
    s, site, theta = load_run(args.run, args.slides, args.centres)
    if args.mode == "shift":
        jobs = [(D, k, sg, d, s, site, theta) for D, k, sg, d in
                itertools.product(DELTAS, KAPPAS, SIGMAS, range(args.draws))]
        cell, summarise = shift_cell, summarise_shift
    else:
        jobs = [(sc, k, sg, d, s, site, theta) for sc, k, sg, d in
                itertools.product(SCEN, MS_KAPPAS, MS_SIGMAS, range(args.draws))]
        cell, summarise = misspec_cell, summarise_misspec
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(cell, jobs, chunksize=4):
            rows += r
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{args.out}_draws.csv.gz", index=False)
    text = (f"{len(s)} biopsies (A {np.sum(site == 0)}, B {np.sum(site == 1)}, C {np.sum(site == 2)}); theta "
            f"{np.round(theta, 2).tolist()}; {args.draws} draws\n" + summarise(df))
    Path(f"{args.out}.txt").write_text(text)
    pd.set_option("display.width", 250)
    print(text)


if __name__ == "__main__":
    main()
