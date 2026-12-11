"""A new reader joins a finished SBL-Full federation (paper, Section 2.6 "New reader" and Appendix A5).

The federation is frozen: per fold, the trained network's case score s_f(x) and cut-points theta_f (`sbl.fl.export`
writes `test_scores.csv`, `anchor_scores.csv` and `heads.json`). The newcomer (PathOS in the paper, a public model
trained on PANDA) grades the slides; only its offsets delta_new are fitted, on the consensus logits
eta_k(x) = s_f(x) - theta_fk. With so few cases they are fitted in an order-preserving form: the first cut-point is
shifted by d1 and every gap between consecutive cut-points is scaled by exp(u_k), with a ridge penalty of 1 on
(d1, u), which keeps the cut-points in order and shrinks the offsets slightly towards zero.

Per draw (50 per seed), each fold's test biopsies are split in half: an archive half (biopsies graded only by the
newcomer) and an evaluation half, the same for every arm. Arms:
  consensus    delta = 0 (no adaptation)
  anchors-k    k of the fold's anchors (random subset per draw), graded by the newcomer
  archive-k    k random biopsies of the archive half
  oracle       fitted on the evaluation half itself
Metrics on the evaluation half against the newcomer's grades: NLL (all biopsies), QWK and bias (mean expected grade of
its head minus its grade) on carcinoma (its grade >= 1). Pooled over folds, averaged over seeds; intervals = 2.5-97.5 %
over draws of the paired difference against `consensus`. Share of improvement = (NLL_consensus - NLL_arm) /
(NLL_consensus - NLL_oracle).

    python -m sbl.new_reader --runs runs/par/sbl_full_s7 runs/par/sbl_full_s8 runs/par/sbl_full_s9 \\
        --slides <manifests>/slides.csv --grades pathos_par.csv --out results/new_reader_par

`--grades`: CSV with `slide_id` (PAR slide id, optionally followed by `_<scanner>`) and `grade` (or `pred`; 0 = benign,
1-5 = ISUP grade group) for every slide (see README: PathOS grades of the PAR Hamamatsu scans).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from sbl.metrics import qwk

KS_ANCHOR, KS_ARCHIVE, DRAWS = (5, 10, 20, 34), (5, 10, 20), 50


def class_probs(eta, d):
    ge = 1 / (1 + np.exp(-(eta - d)))
    cum = np.concatenate([np.ones((len(eta), 1)), ge, np.zeros((len(eta), 1))], 1)
    return np.clip(cum[:, :-1] - cum[:, 1:], 1e-9, 1)


def fit_order_preserving(eta, y, ridge: float = 1.0):
    """delta (K - 1,): first cut-point shifted by d1, gaps scaled by exp(u_k); ridge on (d1, u)."""
    gap = np.median(eta[:, :-1] - eta[:, 1:], axis=0)

    def delta(q):
        return q[0] + np.r_[0.0, np.cumsum(gap * np.exp(q[1:]) - gap)]

    f = lambda q: -np.log(class_probs(eta, delta(q))[np.arange(len(y)), y]).sum() + ridge * (q ** 2).sum()  # noqa: E731
    return delta(minimize(f, np.zeros(eta.shape[1]), method="L-BFGS-B").x)


def scores(eta, d, y):
    p = class_probs(eta, d)
    ge = np.cumsum(p[:, ::-1], 1)[:, ::-1][:, 1:]
    pred = (ge >= 0.5).sum(1)
    car = y >= 1
    return {"NLL": -np.log(p[np.arange(len(y)), y]).mean(), "QWK car": qwk(y[car], pred[car]),
            "bias car": (p[car] @ np.arange(p.shape[1])).mean() - y[car].mean()}


def load(run: Path, slide_of: pd.Series):
    """Consensus logits of the test biopsies and of the anchors, per fold; trained member offsets."""
    test, anc, deltas = [], [], []
    for d in sorted(x for x in run.iterdir() if x.name.startswith("fold_")):
        h = json.loads((d / "heads.json").read_text())
        theta = np.asarray(h["theta"])
        deltas.append(np.asarray(h["delta"]))
        for name, out in (("test_scores.csv", test), ("anchor_scores.csv", anc)):
            s = pd.read_csv(d / name)
            e = pd.DataFrame(s["score"].to_numpy()[:, None] - theta[None],
                             columns=[f"e{k}" for k in range(len(theta))], index=slide_of.loc[s["bag_id"]].to_numpy())
            out.append(e.assign(fold=d.name))
    return pd.concat(test), pd.concat(anc), np.stack(deltas), h["centres"]


def one_seed(test, anc, y, seed_index):
    cols = [c for c in test.columns if c.startswith("e")]
    rows, dlt = [], []
    for draw in range(DRAWS):
        rng = np.random.default_rng([seed_index, draw])
        ev, d = [], {}
        for f in sorted(set(test["fold"])):
            idx = rng.permutation(np.flatnonzero(test["fold"].to_numpy() == f))
            A, V = idx[: len(idx) // 2], idx[len(idx) // 2:]
            ev.append(V)
            af = np.flatnonzero(anc["fold"].to_numpy() == f)
            for k in KS_ANCHOR:
                cal = rng.choice(af, min(k, len(af)), replace=False)
                d.setdefault(f"anchors-{k}", {})[f] = fit_order_preserving(
                    anc[cols].to_numpy()[cal], y.reindex(anc.index[cal]).to_numpy(int))
            for k in KS_ARCHIVE:
                cal = rng.choice(A, k, replace=False)
                d.setdefault(f"archive-{k}", {})[f] = fit_order_preserving(
                    test[cols].to_numpy()[cal], y.reindex(test.index[cal]).to_numpy(int))
            d.setdefault("consensus", {})[f] = np.zeros(len(cols))
        V = np.concatenate(ev)
        e, ye, fv = test[cols].to_numpy()[V], y.reindex(test.index[V]).to_numpy(int), test["fold"].to_numpy()[V]
        for arm, per_fold in d.items():
            rows.append({"draw": draw, "arm": arm, **scores(e, np.stack([per_fold[f] for f in fv]), ye)})
        rows.append({"draw": draw, "arm": "oracle", **scores(e, fit_order_preserving(e, ye), ye)})
        key = f"anchors-{max(KS_ANCHOR)}"
        dlt.append(np.mean([d[key][f] for f in d[key]], axis=0))
    return pd.DataFrame(rows), np.mean(dlt, axis=0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="SBL-Full runs, one per seed.")
    p.add_argument("--slides", type=Path, required=True)
    p.add_argument("--grades", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Output prefix.")
    args = p.parse_args()
    slides = pd.read_csv(args.slides, dtype={"slide_id": str})
    slide_of = slides.set_index("bag_id")["slide_id"].str.upper()
    g = pd.read_csv(args.grades, dtype={"slide_id": str})
    col = "grade" if "grade" in g.columns else "pred"  # PathOS prediction files name it `pred`
    y = pd.Series(g[col].to_numpy(int), index=g["slide_id"].str.split("_").str[0].str.upper())  # c001a_hamamatsu -> C001A
    lines = [f"New reader: {len(y)} graded slides, grade distribution {np.bincount(y, minlength=6).tolist()}"]
    lab = slides.assign(slide_id=slides["slide_id"].str.upper()).set_index("slide_id")
    for ref in [c for c in lab.columns if c in ("r1", "r2", "vir", "consensus")]:
        r = lab[ref].reindex(y.index)
        ok = r.notna() & (r >= 1)
        lines.append(f"  QWK on carcinoma ({ref} >= 1, n = {ok.sum()}) vs {ref}: "
                     f"{qwk(r[ok].astype(int).to_numpy(), y[ok].to_numpy()):.3f}; mean grade difference "
                     f"{(y[ok] - r[ok]).mean():+.2f}")
    res, deltas = [], []
    for i, run in enumerate(args.runs):
        test, anc, mdelta, centres = load(run, slide_of)
        miss = (set(test.index) | set(anc.index)) - set(y.index)
        assert not miss, f"slides without a grade: {sorted(miss)[:5]}"
        r, dmean = one_seed(test, anc, y, i)
        res.append(r.assign(seed=i))
        deltas.append({"new reader (anchors)": dmean.mean(), **{c: mdelta[:, j].mean() for j, c in enumerate(centres)}})
    res = pd.concat(res)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(f"{args.out}_draws.csv.gz", index=False)
    sm = res.groupby(["arm", "draw"])[["NLL", "QWK car", "bias car"]].mean()  # seed mean per draw
    means = sm.groupby("arm").mean()
    tab = means.round(3)
    base = sm.xs("consensus", level="arm")
    for m in ("NLL", "QWK car"):
        diff = {a: sm.xs(a, level="arm")[m] - base[m] for a in tab.index}
        tab[f"d{m} vs cons"] = [f"{diff[a].mean():+.3f} [{diff[a].quantile(.025):+.3f}, {diff[a].quantile(.975):+.3f}]"
                                for a in tab.index]
    gain = base["NLL"].mean() - means["NLL"]
    tab["share of improvement"] = (gain / gain["oracle"]).round(3)
    order = (["consensus"] + [f"anchors-{k}" for k in KS_ANCHOR] + [f"archive-{k}" for k in KS_ARCHIVE] + ["oracle"])
    pd.set_option("display.width", 250)
    lines += ["", "Metrics on the evaluation halves against the new reader's grades; mean over draws of the seed mean;"
              " d = paired over draws [2.5, 97.5 %]", tab.reindex(order).to_string(), "",
              "Mean offset over the boundaries (logit; members: trained sum-zero offsets; new reader: anchors fit):",
              pd.DataFrame(deltas).mean().round(3).to_string()]
    text = "\n".join(lines)
    Path(f"{args.out}.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
