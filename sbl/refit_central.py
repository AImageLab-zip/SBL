"""SBL's final estimation (Eq. 4) applied after training to a centrally trained model, fold by fold.

The network is frozen; its case score on the anchors and on the test biopsies is computed, and (theta, delta, alpha)
are refitted on the anchors' grades from every centre (`sbl.heads.refit_on_anchors`), as for SBL-Fed / -Full in
`sbl.fl.export`. Two kinds of model:

  * ordinal (`sbl.train_central`, e.g. AllLabels, AllLabels + AI reader): s(x) = the MIL score, theta0 = its cut-points;
  * categorical (`sbl.train_tracereg`, TraceReg with or without anchors): s(x) = the expected grade of the consensus
    head p(z | x), theta0 = 0.5, 1.5, ..., K - 1.5.

    python -m sbl.refit_central --run runs/par/alllabels_ai_s7 --kind ordinal --centres r1 r2 vir \\
        --features-root <features>/par3c --test-set <manifests>/merged/crossed --anchor-set <manifests>/merged/anchors34_d0

Writes `<run>/<fold>/test_predictions_refit.csv` (heads consensus and every centre) and `refit.json`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sbl.data import make_loader
from sbl.fl.export import write
from sbl.heads import head_probs, refit_on_anchors
from sbl.models import GatedAttentionMIL
from sbl.scoring import load_phase1, score_bags


def load_categorical(fold_dir: Path, cfg: dict) -> GatedAttentionMIL:
    model = GatedAttentionMIL(cfg["input_dim"], cfg["attention_dim"], cfg["hidden_dim"], cfg["dropout"],
                              output_dim=cfg["num_classes"])
    model.load_state_dict(torch.load(fold_dir / "model.pt", map_location="cpu")["model"])
    return model.eval()


@torch.no_grad()
def expected_grade_scores(model: GatedAttentionMIL, manifest: pd.DataFrame, features_root: Path, device,
                          num_workers: int = 4) -> np.ndarray:
    """Expected grade of the categorical consensus head p(z | x), every patch."""
    out = []
    for bags, _, _ in make_loader(manifest, features_root, [], 16, train=False, num_workers=num_workers):
        logits, _ = model([b.to(device) for b in bags])
        p = torch.softmax(logits, dim=-1)
        out.append((p * torch.arange(p.shape[-1], device=p.device)).sum(-1).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--kind", choices=["ordinal", "categorical"], required=True)
    p.add_argument("--centres", nargs="+", required=True)
    p.add_argument("--features-root", type=Path, required=True)
    p.add_argument("--test-set", type=Path, required=True)
    p.add_argument("--anchor-set", type=Path, required=True)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for fold_dir in sorted(d for d in args.run.iterdir() if d.name.startswith("fold_")):
        fold = fold_dir.name
        test = pd.read_csv(args.test_set / fold / "test_manifest.csv")
        anchors = pd.read_csv(args.anchor_set / fold / "train_manifest.csv")
        if args.kind == "ordinal":
            model = load_phase1(fold_dir).to(device)
            theta0 = model.cutpoints.thresholds().detach().cpu().numpy()
            s, sa = (score_bags(model.mil, m, args.features_root, device, num_workers=args.num_workers)
                     for m in (test, anchors))
        else:
            cfg = json.loads((fold_dir / "config.json").read_text())
            model = load_categorical(fold_dir, cfg).to(device)
            theta0 = np.arange(cfg["num_classes"] - 1) + 0.5
            s, sa = (expected_grade_scores(model, m, args.features_root, device, args.num_workers)
                     for m in (test, anchors))
        grades = anchors[[f"label_{c}" for c in args.centres]].to_numpy().astype(int)
        head, d, alpha = refit_on_anchors(theta0, sa, grades)
        th = head.thresholds().detach().numpy()
        heads = {"consensus": head_probs(th, s, alpha)}
        heads.update({c: head_probs(th, s, alpha, d[i]) for i, c in enumerate(args.centres)})
        write(fold_dir / "test_predictions_refit.csv", test["bag_id"], heads)
        (fold_dir / "refit.json").write_text(json.dumps({"theta": th.tolist(), "delta": d.tolist(), "alpha": alpha}))
        print(f"{fold}: {len(anchors)} anchors, alpha {alpha:.3f}", flush=True)


if __name__ == "__main__":
    main()
