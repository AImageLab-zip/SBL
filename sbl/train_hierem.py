"""HierEM competitor (Yan et al., MICCAI 2026) adapted to ordinal MIL grading, centralised, fold by fold.

HierEM (github.com/yanwenCi/HierEM) handles multi-site data where every case is graded only by its own site: a latent
true label z, each site a rater whose confusion has sum-zero site effects with a Gaussian prior, and an outer EM.
Ordinal / multi-class form (K = 6, benign, GG1-GG5), which reduces to the original for K = 2:

  prior        p(z | x) = gated-attention MIL + cumulative-link head (theta), as for every other model
  site rater   C_s[z, j] = softmax_j(M[z, j] + A_s[z, j]), sum_s A_s = 0, A ~ N(0, 0.5^2); M free, initialised so that
               C = 0.9 on the diagonal
  E-step       q_b(z) ∝ p(z | x_b) C_{s(b)}[z, y_b]
  theta step   loss = gamma * CE(q, p) + (1 - gamma) * NLL(y | p), gamma = 0.5 * sigmoid ramp over the EM iterations
  phi step     N_s[z, j] = sum over site-s bags with grade j of q_b(z); minimise -sum N log C + |A|^2 / (2 sigma^2)
               (L-BFGS, 25 steps), then re-centre A
The per-case effects of the original are omitted: with one grade per biopsy they are fixed by the prior alone.
Schedule: 6 EM iterations x 5 epochs = 30 epochs, last model.

    python -m sbl.train_hierem --config configs/par/central.yaml --folds-dir <manifests>/merged/nested \\
        --features-root <features>/par3c --centres r1 r2 vir --seed 7 --output-dir runs/par/hierem_s7

Predictions: head `consensus` = p(z | x), head `<centre>` = p(z | x) C_centre (layout of `sbl.train_central`).
`--selftest` runs CPU checks (C = I gives the plain NLL; EM on a crossed synthetic design recovers known confusions).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from sbl.data import fold_names, make_loader, read_fold, seed_everything
from sbl.models import GlobalOrdinalMIL
from sbl.train_central import save_predictions


class SiteRaters(nn.Module):
    def __init__(self, num_sites: int, K: int, init_rel: float = 0.9, sigma_a: float = 0.5):
        super().__init__()
        off = (1.0 - init_rel) / (K - 1)
        m0 = torch.full((K, K), math.log(off)) + torch.eye(K) * (math.log(init_rel) - math.log(off))
        self.M = nn.Parameter(m0)
        self.A_raw = nn.Parameter(torch.zeros(num_sites, K, K))
        self.sigma_a = sigma_a

    def A(self) -> torch.Tensor:
        return self.A_raw - self.A_raw.mean(dim=0, keepdim=True)

    def log_C(self) -> torch.Tensor:  # (S, K, K), rows z, columns j
        return torch.log_softmax(self.M.unsqueeze(0) + self.A(), dim=-1)

    def objective(self, counts: torch.Tensor) -> torch.Tensor:
        return -(counts * self.log_C()).sum() + (self.A() ** 2).sum() / (2 * self.sigma_a ** 2)

    def fit(self, counts: torch.Tensor, steps: int = 25) -> float:
        opt = torch.optim.LBFGS(self.parameters(), lr=1.0, max_iter=steps)

        def closure():
            opt.zero_grad()
            loss = self.objective(counts)
            loss.backward()
            return loss

        loss = opt.step(closure)
        with torch.no_grad():
            self.A_raw.sub_(self.A_raw.mean(dim=0, keepdim=True))
        return float(loss)


def posterior(log_p: torch.Tensor, log_C: torch.Tensor, mask: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """q(z) ∝ p(z | x) prod over the grades present of C_s[z, y_s]; mask, y: (B, S), y clamped to >= 0."""
    lik = sum(mask[:, s, None] * log_C[s, :, y[:, s]].T for s in range(log_C.shape[0]))  # (B, K)
    return torch.softmax(log_p + lik, dim=1)


def sigmoid_ramp(t: int, T: int, max_val: float = 0.5, k: float = 10.0) -> float:
    if T <= 0:
        return max_val
    s = lambda x: 1.0 / (1.0 + math.exp(-k * (x - 0.5)))  # noqa: E731
    return max_val * (s(t / T) - s(0.0)) / (s(1.0) - s(0.0))


def reads_of(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    present = labels >= 0
    assert (present.sum(1) == 1).all(), "every training biopsy needs exactly one grade (its own centre's)"
    return present.float(), labels.clamp(min=0)


@torch.no_grad()
def heads(model, raters, loader, device):
    model.eval()
    C = torch.exp(raters.log_C().detach()).to(device)
    ids, out = [], []
    for bags, _, bag_ids in loader:
        log_p, _ = model([b.to(device) for b in bags])
        p = torch.exp(log_p)
        out.append(torch.cat([p.unsqueeze(1), torch.einsum("bz,szj->bsj", p, C)], dim=1).cpu().numpy())
        ids += bag_ids
    return ids, np.concatenate(out)


def run_fold(args, cfg, fold: str, device) -> None:
    K = cfg["num_classes"]
    out = args.output_dir / fold
    cols = [f"label_{c}" for c in args.centres]
    man = read_fold(args.folds_dir, fold)
    train = man["train"][(man["train"][cols] >= 0).any(axis=1)].reset_index(drop=True)
    model = GlobalOrdinalMIL(K, cfg["input_dim"], cfg["attention_dim"], cfg["hidden_dim"], cfg["dropout"])
    reads = train[cols].to_numpy()
    model.cutpoints.init_from_labels(reads[reads >= 0])
    model = model.to(device)
    raters = SiteRaters(len(args.centres), K, args.init_rel, args.sigma_a)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    train_loader = make_loader(train, args.features_root, cols, cfg["batch_size"], train=True,
                               max_bag_size=cfg["max_bag_size"], num_workers=cfg["num_workers"])
    count_loader = make_loader(train, args.features_root, cols, cfg["batch_size"], train=False,
                               num_workers=cfg["num_workers"])
    epochs_per_em = cfg["epochs"] // args.em_iters
    history = []
    for t in range(args.em_iters):
        gamma = sigmoid_ramp(t, args.em_iters - 1, args.gamma_max)
        log_C = raters.log_C().detach().to(device)
        for e in range(epochs_per_em):  # theta M-step, local E-step per batch with the current phi
            model.train()
            tot, n = 0.0, 0
            for bags, labels, _ in train_loader:
                labels = labels.to(device).long()
                mask, y = reads_of(labels)
                log_p, _ = model([b.to(device) for b in bags])
                q = posterior(log_p.detach(), log_C, mask, y)
                hard = -(log_p.gather(1, y) * mask).sum(1) / mask.sum(1)
                loss = gamma * -(q * log_p).sum(1).mean() + (1 - gamma) * hard.mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(bags)
                n += len(bags)
            history.append({"em": t, "epoch": t * epochs_per_em + e + 1, "gamma": gamma, "loss": tot / n})
            print(f"{fold} EM {t + 1}/{args.em_iters} epoch {e + 1}: gamma {gamma:.3f} loss {tot / n:.4f}", flush=True)
        model.eval()  # global E-step: expected counts N_s[z, j]
        counts = torch.zeros(len(args.centres), K, K)
        with torch.no_grad():
            for bags, labels, _ in count_loader:
                labels = labels.to(device).long()
                mask, y = reads_of(labels)
                log_p, _ = model([b.to(device) for b in bags])
                q, mask, y = posterior(log_p, log_C, mask, y).cpu(), mask.cpu(), y.cpu()
                for b in range(len(y)):
                    for s in torch.nonzero(mask[b])[:, 0]:
                        counts[s, :, y[b, s]] += q[b]
        raters.fit(counts, args.phi_steps)

    out.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        loader = make_loader(man[split], args.features_root, [], cfg["batch_size"], train=False,
                             num_workers=cfg["num_workers"])
        ids, probs = heads(model, raters, loader, device)
        save_predictions(ids, probs, ["consensus"] + list(args.centres), out / f"{split}_predictions.csv")
    (out / "hierem_phi.json").write_text(json.dumps(
        {"centres": args.centres, "C": torch.exp(raters.log_C()).detach().numpy().round(6).tolist(),
         "A": raters.A().detach().numpy().round(6).tolist(), "history": history}))
    torch.save({"model": model.state_dict(), "raters": raters.state_dict()}, out / "model.pt")


def selftest() -> None:
    torch.manual_seed(0)
    K, S = 6, 3
    raters = SiteRaters(S, K)  # (1) C = I: the soft target is the one-hot grade, the loss the plain NLL
    with torch.no_grad():
        raters.M.copy_(torch.eye(K) * 50.0)
    log_p = torch.log_softmax(torch.randn(8, K), 1)
    y, site = torch.randint(0, K, (8,)), torch.randint(0, S, (8,))
    labels = torch.full((8, S), -1)
    labels[torch.arange(8), site] = y
    mask, yy = reads_of(labels)
    q = posterior(log_p, raters.log_C(), mask, yy)
    assert torch.allclose(q, nn.functional.one_hot(y, K).float(), atol=1e-6)
    n = 4000  # (2) crossed synthetic design with known confusions: EM on phi recovers them
    z = torch.randint(0, K, (n,))
    true = torch.zeros(S, K, K)
    for s, shift in enumerate((+1, -1, 0)):
        for i in range(K):
            true[s, i, i] = 0.7
            true[s, i, min(max(i + shift, 0), K - 1)] += 0.2 if shift else 0.0
            true[s, i] += 0.1 / K
            true[s, i] /= true[s, i].sum()
    prior = torch.log_softmax(2.0 * nn.functional.one_hot(z, K).float() + 0.5 * torch.randn(n, K), 1)
    reads = torch.stack([torch.multinomial(true[s][z], 1)[:, 0] for s in range(S)], 1)
    raters = SiteRaters(S, K)
    for _ in range(15):
        q = posterior(prior, raters.log_C().detach(), torch.ones(n, S), reads)
        counts = torch.zeros(S, K, K)
        for s in range(S):
            counts[s].index_add_(1, reads[:, s], q.T)
        raters.fit(counts, 25)
    err = (torch.exp(raters.log_C()).detach() - true).abs().max().item()
    assert err < 0.08, err
    print(f"selftest OK (crossed recovery max |C - C_true| = {err:.3f})")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, help="YAML with the shared hyper-parameters (configs/par/central.yaml).")
    p.add_argument("--folds-dir", type=Path)
    p.add_argument("--features-root", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--centres", nargs="+", help="Sites; training grades in label_<centre> (own biopsies only).")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--folds", nargs="*")
    p.add_argument("--epochs", type=int)
    p.add_argument("--em-iters", type=int, default=6)
    p.add_argument("--phi-steps", type=int, default=25)
    p.add_argument("--sigma-a", type=float, default=0.5)
    p.add_argument("--init-rel", type=float, default=0.9)
    p.add_argument("--gamma-max", type=float, default=0.5)
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args(argv)
    if args.selftest:
        selftest()
        return
    cfg = {"epochs": 30, "batch_size": 32, "lr": 5e-4, "weight_decay": 1e-4, "max_bag_size": 512, "num_classes": 6,
           "input_dim": 1536, "attention_dim": 128, "hidden_dim": 64, "dropout": 0.5, "num_workers": 4}
    if args.config:
        cfg.update({k: v for k, v in (yaml.safe_load(args.config.read_text()) or {}).items() if k in cfg})
    if args.epochs:
        cfg["epochs"] = args.epochs
    if cfg["epochs"] % args.em_iters:
        args.em_iters = math.gcd(cfg["epochs"], args.em_iters)  # smoke runs with few epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for fold in args.folds or fold_names(args.folds_dir):
        if (args.output_dir / fold / "test_predictions.csv").exists():
            print(f"{fold}: exists, skipped")
            continue
        seed_everything(args.seed)
        run_fold(args, cfg, fold, device)


if __name__ == "__main__":
    main()
