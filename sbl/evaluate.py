"""Grading tables (paper Table 1, Table A1, anchors sweep): consensus and own-head QWK / MAE on carcinoma biopsies, mean
over seeds, paired patient bootstrap and equivalence marks.

    python -m sbl.evaluate configs/par/table1.yaml --slides <manifests>/slides.csv      # -> results/table1*

The table file lists the rows; each row has `runs`, run directories relative to `--runs` with `{seed}` (and `{centre}`)
placeholders, and optionally
  file:     prediction file in each fold directory (default test_predictions.csv; test_predictions_refit.csv for the
            rows with the final estimation);
  ensemble: true to average the class probabilities of the row's runs of the same seed (SBL-Loc ensemble);
            otherwise every run counts as one model and the row is the mean over models and seeds (SBL-Loc single:
            three centre models x three seeds).
A run's head for centre c is `prob_<c>_k`; a run without it (consensus-trained) uses its consensus head for every
centre. Metrics (`sbl.metrics`): consensus = common-scale head against the consensus on biopsies with consensus >= 1;
own = each centre's head against its own grades on the biopsies it collected and graded >= 1, averaged over centres.

Statistics (fixed before the experiments): 1,000 paired patient-bootstrap resamples of the seed-mean metric (seed 0),
95 % percentile intervals of the differences. Against `reference`, each of the four columns gets a mark:
  =   equivalent: the interval of the difference lies within +-0.05 QWK / +-0.10 MAE (the paper's three-bar sign)
  -   significantly worse (interval excludes 0) and not equivalent
  +   significantly better and not equivalent
  ~   not significantly different, equivalence not established
Differences against every row listed in `compare` (e.g. SBL-Full) are written to the pairs file too.
Outputs: <out>.csv (values with marks), <out>_points.csv, <out>_pairs.csv (A, B, metric, diff, lo, hi, sig, equiv).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sbl.metrics import LOWER_IS_BETTER, PatientBootstrap, table_metrics

K = 6
METRICS = ("cons QWK", "cons MAE", "own QWK", "own MAE")
MARGIN = {"QWK": 0.05, "MAE": 0.10}
REFS: pd.DataFrame | None = None
CENTRES: list[str] = []
MODELS: dict[str, list[dict[str, np.ndarray]]] = {}
PARTIAL = False


def load_run(run: Path, file: str) -> dict[str, np.ndarray]:
    files = sorted(run.glob(f"fold_*/{file}"))
    if not files:
        raise FileNotFoundError(f"{run}: no fold_*/{file}")
    df = pd.concat([pd.read_csv(f) for f in files]).set_index("bag_id")
    pos = REFS.index.get_indexer(df.index)
    assert (pos >= 0).all() and len(set(pos)) == len(pos), f"{run}: unknown or repeated test biopsies"
    assert PARTIAL or len(pos) == len(REFS), f"{run}: {len(pos)} of {len(REFS)} test biopsies (all folds needed)"
    out = {}
    for head in ("consensus", *CENTRES):
        cols = [f"prob_{head}_{k}" for k in range(K)]
        if not set(cols) <= set(df.columns):
            continue
        a = np.full((len(REFS), K), np.nan)
        a[pos] = np.clip(df[cols].to_numpy(), 1e-7, 1)
        out["cons" if head == "consensus" else head] = a
    for c in CENTRES:
        out.setdefault(c, out["cons"])
    return out


def row_models(row: dict, runs_root: Path, seeds: list[int]) -> list[dict[str, np.ndarray]]:
    file = row.get("file", "test_predictions.csv")
    models = []
    for seed in seeds:
        paths = list(dict.fromkeys(r.format(seed=seed, centre=c) for r in row["runs"] for c in CENTRES))
        prs = [load_run(runs_root / p, file) for p in paths]
        if row.get("ensemble"):
            models.append({h: np.mean([p[h] for p in prs], axis=0) for h in prs[0]})
        else:
            models += prs
    return models


def stats(idx: np.ndarray) -> dict[str, pd.Series]:
    """Per row: mean over its models of the four metrics on the rows idx."""
    out = {}
    for name, models in MODELS.items():
        per = []
        for pr in models:
            q = table_metrics(pr, REFS, CENTRES, idx, "qwk", consensus="consensus")
            m = table_metrics(pr, REFS, CENTRES, idx, "mae", consensus="consensus")
            per.append({"cons QWK": q["cons"], "cons MAE": m["cons"], "own QWK": q["own"], "own MAE": m["own"]})
        out[name] = pd.DataFrame(per).mean()
    return out


def mark(d0: float, lo: float, hi: float, metric: str) -> str:
    kind = metric.split()[1]
    if lo >= -MARGIN[kind] and hi <= MARGIN[kind]:
        return "="
    if lo > 0 or hi < 0:
        return "-" if (d0 < 0) != LOWER_IS_BETTER[kind.lower()] else "+"
    return "~"


def main() -> None:
    global REFS, PARTIAL
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("table", type=Path)
    p.add_argument("--slides", type=Path, required=True, help="slides.csv of datasets/par/build_study.py")
    p.add_argument("--runs", type=Path, default=Path("runs/par"))
    p.add_argument("--out", type=Path, help="Output prefix (default results/<table name>).")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="+", help="Override the seeds of the table spec.")
    p.add_argument("--allow-partial", action="store_true", help="Evaluate on the biopsies the runs cover (smoke tests).")
    args = p.parse_args()
    spec = yaml.safe_load(args.table.read_text())
    args.out = args.out or Path("results") / args.table.stem
    CENTRES[:] = spec["centres"]
    REFS = pd.read_csv(args.slides).set_index("bag_id").astype({c: float for c in [*spec["centres"], "consensus"]})
    PARTIAL = args.allow_partial
    seeds = args.seeds or spec["seeds"]
    if PARTIAL:  # keep the biopsies of the first row's prediction files
        r0 = spec["rows"][0]
        first = args.runs / r0["runs"][0].format(seed=seeds[0], centre=CENTRES[0])
        ids = pd.concat([pd.read_csv(f, usecols=["bag_id"])
                         for f in first.glob(f"fold_*/{r0.get('file', 'test_predictions.csv')}")])
        REFS = REFS.loc[ids["bag_id"]]
    for row in spec["rows"]:
        MODELS[row["name"]] = row_models(row, args.runs, seeds)
    point = stats(np.arange(len(REFS)))
    boot = PatientBootstrap(REFS["patient_id"], args.n_boot, 0)
    with ProcessPoolExecutor(args.workers) as pool:
        samples = list(pool.map(stats, boot.samples, chunksize=10))
    table = pd.DataFrame(point).T[list(METRICS)]
    shown = table.round(3).astype(str)
    ref, compare = spec.get("reference"), spec.get("compare", [])
    pairs = []
    for name in MODELS:
        for other in [ref, *compare]:
            if other is None or other == name or other not in MODELS:
                continue
            for metric in METRICS:
                d0 = point[name][metric] - point[other][metric]
                d = np.array([s[name][metric] - s[other][metric] for s in samples])
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                m = mark(d0, lo, hi, metric)
                pairs.append({"A": name, "B": other, "metric": metric, "diff": d0, "lo": lo, "hi": hi,
                              "sig": bool(lo > 0 or hi < 0), "equiv": m == "="})
                if other == ref:
                    shown.loc[name, metric] += f" {m}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(f"{args.out}_points.csv")
    pd.DataFrame(pairs).to_csv(f"{args.out}_pairs.csv", index=False)
    shown.to_csv(f"{args.out}.csv")
    pd.set_option("display.width", 200)
    print(f"Marks against {ref}: = equivalent, - significantly worse, + significantly better, ~ neither\n")
    print(shown.to_string())


if __name__ == "__main__":
    main()
