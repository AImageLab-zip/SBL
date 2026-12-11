"""CROWDLAB competitor: fuse each centre's grade with the AI reader's grade into one label, then train FedAvg on it.

CROWDLAB (Goh, Tkachenko, Mueller, NeurIPS 2022 HILL workshop; `cleanlab.multiannotator`) combines several annotators'
labels with a classifier's out-of-sample class probabilities into one consensus label per case, weighting each source
by its estimated quality. Per centre (locally: nothing leaves the centre) and per fold, on the training biopsies only:

  annotators   the centre's own grade (`label`) and the AI reader's grade (`label_ai`; -1 = missing, then the biopsy has
               only its own grade)
  pred_probs   out-of-fold probabilities of a multinomial logistic regression on the mean-pooled bag embedding, trained
               on the centre's grades (5-fold inner cross-validation grouped by patient, inside the training split)

The fused label replaces `label` in the training manifest (original grade kept in `label_read`); validation and test
manifests are copied unchanged. FedAvg is then trained on the new set (`--set manifest_set=own_crowdlab`).

    pip install cleanlab==2.7.1
    python -m sbl.crowdlab --manifests <manifests> --centres r1 r2 vir --features-root <features>/par3c
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

K = 6


def oof_probs(x: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    out = np.zeros((len(y), K))
    for tr, te in GroupKFold(n_splits=5).split(x, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, random_state=seed))
        clf.fit(x[tr], y[tr])
        out[np.ix_(te, clf.classes_)] = clf.predict_proba(x[te])
    out = out + 1e-4  # classes absent from an inner training split
    return out / out.sum(1, keepdims=True)


def fuse(read: np.ndarray, ai: np.ndarray, pred_probs: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    from cleanlab.multiannotator import get_label_quality_multiannotator
    labels = pd.DataFrame({"read": read.astype(float), "ai": np.where(ai >= 0, ai, np.nan)})
    res = get_label_quality_multiannotator(labels, pred_probs, verbose=False)
    return res["label_quality"]["consensus_label"].to_numpy().astype(int), res["annotator_stats"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifests", type=Path, required=True)
    p.add_argument("--centres", nargs="+", required=True)
    p.add_argument("--features-root", type=Path, required=True)
    p.add_argument("--src-set", default="own")
    p.add_argument("--dst-set", default="own_crowdlab")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    cache: dict[str, np.ndarray] = {}

    def mean_embedding(bag: str) -> np.ndarray:
        if bag not in cache:
            with np.load(args.features_root / f"{bag}.npz", allow_pickle=True) as z:
                cache[bag] = np.asarray(z["features"], dtype=np.float32).mean(axis=0)
        return cache[bag]

    for c in args.centres:
        src, dst = args.manifests / f"{c}_client" / args.src_set, args.manifests / f"{c}_client" / args.dst_set
        for fold in sorted(d for d in src.glob("fold_*") if d.is_dir()):
            out = dst / fold.name
            out.mkdir(parents=True, exist_ok=True)
            for split in ("val", "test"):
                shutil.copy(fold / f"{split}_manifest.csv", out / f"{split}_manifest.csv")
            m = pd.read_csv(fold / "train_manifest.csv", dtype={"bag_id": str, "patient_id": str})
            x = np.stack([mean_embedding(b) for b in m["bag_id"]])
            read, ai = m["label"].to_numpy().astype(int), m["label_ai"].to_numpy().astype(int)
            fused, stats = fuse(read, ai, oof_probs(x, read, m["patient_id"].to_numpy(), args.seed))
            m["label_read"] = read
            m["label"] = fused
            m.to_csv(out / "train_manifest.csv", index=False)
            print(f"{c} {fold.name}: {len(m)} biopsies, label changed for {(fused != read).mean():.3f}; quality own "
                  f"{stats.loc['read', 'annotator_quality']:.3f}, AI {stats.loc['ai', 'annotator_quality']:.3f}")


if __name__ == "__main__":
    main()
