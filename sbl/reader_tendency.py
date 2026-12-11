"""Reader tendency (paper, Section 2.6 "Reader tendency" and Fig. 5): place the readers of a multi-reader cohort on one
scale with the score of a trained SBL-Full model fixed.

For every model of the given SBL-Full runs (one per fold and seed), eta_k(x) = s(x) - theta_k (k = GG >= 1 .. 5),
averaged over the models:
  * the training cohort (`--slides`, PAR): out of fold, each biopsy scored by the fold model that tested it
    (`test_scores.csv` and `heads.json` of `sbl.fl.export`), mean over seeds;
  * an external cohort (`--external-features`, PBGG): every fold model of every run scores every bag (zero-shot).
Each reader's offsets at the four carcinoma boundaries are fitted on the cases it calls carcinoma (GG >= 1),
conditional on carcinoma: P(y >= k | y >= 1) = sigmoid(eta_k - delta_k), k = 2..5, in the order-preserving form of
`sbl.new_reader` (shift d free, gap scaling with ridge 1). The reference head has the mean offsets of the cohort's human
readers (AI readers are shown but never enter the reference). On the cohort's carcinoma cases (median of the human
readers >= 1):
  boundary effect  b_rk = mean_i [sigmoid(eta_ik - delta_rk) - sigmoid(eta_ik - g_k)]  (x 100 = percentage points)
  tendency         T_r  = sum_k b_rk, the difference in mean grade group; positive = grades higher than the reference
Model-free check: each human reader's mean grade minus the median of the other humans, on cases both call carcinoma.
95 % intervals: 500 bootstrap resamples of patients (cases for PBGG), reference refitted in every resample.

    python -m sbl.reader_tendency --runs runs/par/sbl_full_s{7,8,9} \\
        --slides <manifests>/slides.csv --humans r1 r2 r3 --ai vir ai \\
        --external-features <features>/pbgg --external-grades <pbgg>/pbgg_grades.csv \\
        --external-ai <pathos>/pbgg_pathos.csv --out results/reader_tendency

`--external-grades`: CSV with `slide_id` and one column per reader (P01 ... P11), from `datasets/pbgg/parse_grades.py`.
`--external-ai`: optional CSV with `slide_id` and `grade` of an AI reader (PathOS in the paper).
In the paper PBGG was scored with the SBL-Full models trained on the private cohort, which are not distributed; with the PAR
models the PBGG numbers differ from the paper's.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from sbl.fl.job import GLOBAL_MODEL
from sbl.scoring import load_global, score_bags


def sig(z):
    return 1 / (1 + np.exp(-z))


def fit_car(eta, y):
    """delta_k for k = GG >= 2..5 from carcinoma grades (y >= 1), conditional on y >= 1."""
    e = eta[:, 1:]
    gap = np.median(e[:, :-1] - e[:, 1:], axis=0)
    yy = y - 1

    def delta(q):
        return q[0] + np.r_[0.0, np.cumsum(gap * np.exp(q[1:]) - gap)]

    def f(q):
        ge = 1 / (1 + np.exp(-(e - delta(q))))
        cum = np.concatenate([np.ones((len(e), 1)), ge, np.zeros((len(e), 1))], 1)
        p = np.clip(cum[:, :-1] - cum[:, 1:], 1e-9, 1)
        return -np.log(p[np.arange(len(yy)), yy]).sum() + (q[1:] ** 2).sum()

    return delta(minimize(f, np.zeros(4), method="L-BFGS-B").x)


def raw_bias(reads, r, humans):
    others = [h for h in humans if h != r]
    om = reads[others].median(axis=1, skipna=True)
    ok = reads[r].notna() & (reads[r] >= 1) & om.notna() & (om >= 1)
    return (reads.loc[ok, r] - om[ok]).mean()


def carcinoma(d, reads):
    return (reads[d["humans"]].median(axis=1, skipna=True) >= 1).to_numpy()


def measure(d, idx):
    eta, reads = d["eta"][idx], d["reads"].iloc[idx].reset_index(drop=True)
    dl = {}
    for r in d["humans"] + d["ai"]:
        ok = (reads[r].notna() & (reads[r] >= 1)).to_numpy()
        dl[r] = fit_car(eta[ok], reads.loc[ok, r].to_numpy().astype(int))
    g = np.mean([dl[h] for h in d["humans"]], axis=0)
    e = eta[carcinoma(d, reads)][:, 1:]
    base = sig(e - g[None])
    b = {r: (sig(e - v[None]) - base).mean(0) for r, v in dl.items()}
    return b, {r: raw_bias(reads, r, d["humans"]) for r in d["humans"]}


def boot_idx(unit, rng):
    u = np.unique(unit)
    pick = rng.choice(u, len(u), replace=True)
    pos = pd.Series(np.arange(len(unit))).groupby(unit).apply(list)
    return np.concatenate([pos[x] for x in pick])


def training_cohort(runs, slides, humans, ai):
    """Out-of-fold consensus logits, mean over the runs (seeds)."""
    acc = []
    for run in runs:
        parts = []
        for d in sorted(x for x in run.iterdir() if x.name.startswith("fold_")):
            th = np.asarray(json.loads((d / "heads.json").read_text())["theta"])
            s = pd.read_csv(d / "test_scores.csv")
            parts.append(pd.DataFrame(s["score"].to_numpy()[:, None] - th[None], index=s["bag_id"]))
        acc.append(pd.concat(parts))
    eta = (sum(acc) / len(acc)).sort_index()
    lab = pd.read_csv(slides).set_index("bag_id").loc[eta.index]
    return dict(name="training cohort", eta=eta.to_numpy(), reads=lab[humans + ai].astype(float).reset_index(drop=True),
                humans=humans, ai=ai, unit=lab["patient_id"].astype(str).to_numpy())


def external_cohort(runs, features, grades, ai_csv, device, humans=None):
    lab = pd.read_csv(grades, dtype={"slide_id": str}).sort_values("slide_id").reset_index(drop=True)
    humans = humans or [c for c in lab.columns if c != "slide_id" and pd.api.types.is_numeric_dtype(lab[c])]
    man = lab[["slide_id"]].rename(columns={"slide_id": "bag_id"})
    etas = []
    for run in runs:
        for d in sorted(x for x in run.iterdir() if x.name.startswith("fold_")):
            model = load_global(d / GLOBAL_MODEL).to(device)
            th = model.cutpoints.thresholds().detach().cpu().numpy()
            etas.append(score_bags(model.mil, man, features, device)[:, None] - th[None])
    reads = lab[humans].astype(float)
    ai = []
    if ai_csv is not None:
        a = pd.read_csv(ai_csv, dtype={"slide_id": str}).set_index("slide_id")
        a = a["grade" if "grade" in a.columns else "pred"]
        reads["AI"] = a.loc[lab["slide_id"]].to_numpy(float)
        ai = ["AI"]
    return dict(name="external cohort", eta=np.mean(etas, 0), reads=reads, humans=humans, ai=ai,
                unit=lab["slide_id"].to_numpy())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="SBL-Full runs (one per seed).")
    p.add_argument("--slides", type=Path, help="slides.csv of the training cohort (with the readers' grades).")
    p.add_argument("--humans", nargs="+", default=["r1", "r2", "r3"])
    p.add_argument("--ai", nargs="*", default=["vir", "ai"])
    p.add_argument("--external-features", type=Path)
    p.add_argument("--external-grades", type=Path)
    p.add_argument("--external-ai", type=Path)
    p.add_argument("--external-humans", nargs="*", help="Reader columns of --external-grades (default: every numeric column).")
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--out", type=Path, required=True, help="Output prefix.")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cohorts = []
    if args.slides:
        cohorts.append(training_cohort(args.runs, args.slides, args.humans, args.ai))
    if args.external_features:
        cohorts.append(external_cohort(args.runs, args.external_features, args.external_grades, args.external_ai,
                                       device, args.external_humans))
    rows, lines = [], []
    for d in cohorts:
        b0, raw0 = measure(d, np.arange(len(d["eta"])))
        rng = np.random.default_rng(0)
        bb = [measure(d, boot_idx(d["unit"], rng)) for _ in range(args.n_boot)]
        for r in d["humans"] + d["ai"]:
            arr = np.array([x[0][r] for x in bb])
            row = {"cohort": d["name"], "reader": r, "kind": "human" if r in d["humans"] else "AI",
                   "n_carcinoma_cases": int(carcinoma(d, d["reads"]).sum()), "tendency_gg": b0[r].sum(),
                   "lo": np.quantile(arr.sum(1), .025), "hi": np.quantile(arr.sum(1), .975)}
            for k in range(4):
                row[f"pp_GG{k + 2}"] = 100 * b0[r][k]
                row[f"pp_GG{k + 2}_lo"], row[f"pp_GG{k + 2}_hi"] = 100 * np.quantile(arr[:, k], [.025, .975])
            if r in d["humans"]:
                row["raw_bias_gg"] = raw0[r]
            rows.append(row)
        h = d["humans"]
        t0 = {r: b0[r].sum() for r in h}
        spread = [max(x[0][r].sum() for r in h) - min(x[0][r].sum() for r in h) for x in bb]
        lines.append(f"{d['name']}: {len(d['eta'])} cases, humans {h}; tendency spread (max - min) "
                     f"{max(t0.values()) - min(t0.values()):.2f} [{np.quantile(spread, .025):.2f}, "
                     f"{np.quantile(spread, .975):.2f}] GG")
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{args.out}.csv", index=False)
    pd.set_option("display.width", 250)
    text = "\n".join(lines) + "\n\n" + df.round(3).to_string(index=False)
    Path(f"{args.out}.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
