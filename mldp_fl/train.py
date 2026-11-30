"""Federated training with two levels of differential privacy.

Examples
--------
Smoke test on synthetic images (about a minute on a laptop CPU)::

    python -m mldp_fl.train --synthetic --rounds 3 --image-size 32

Five hospitals on LC25000 (lung subset), both privacy levels on::

    python -m mldp_fl.train --data-dir data/lc25000_lung --num-clients 5 --rounds 30 \
        --partition dirichlet --alpha 0.5 --local-target-epsilon 8
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .client import Hospital
from .data import classes_of, load_datasets, partition, targets_of
from .evaluate import metrics, predict, report, save_confusion_matrix
from .models import build_model
from .privacy import ServerDP, noise_for_target


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = p.add_argument_group("data")
    d.add_argument("--data-dir", help="ImageFolder root (class sub-folders), or a folder with train/ and test/")
    d.add_argument("--synthetic", action="store_true", help="use synthetic images (smoke tests only)")
    d.add_argument("--synthetic-samples", type=int, default=600)
    d.add_argument("--image-size", type=int, default=64)
    d.add_argument("--test-size", type=float, default=0.2)

    f = p.add_argument_group("federation")
    f.add_argument("--mode", choices=["federated", "centralized"], default="federated")
    f.add_argument("--num-clients", type=int, default=5, help="number of hospitals")
    f.add_argument("--clients-per-round", type=int, default=None, help="default: all")
    f.add_argument("--rounds", type=int, default=20)
    f.add_argument("--local-epochs", type=int, default=1)
    f.add_argument("--partition", choices=["iid", "dirichlet"], default="iid")
    f.add_argument("--alpha", type=float, default=0.5, help="Dirichlet concentration")
    f.add_argument("--server-lr", type=float, default=1.0)

    m = p.add_argument_group("model")
    m.add_argument("--arch", choices=["cnn", "resnet18"], default="cnn")
    m.add_argument("--pretrained", action="store_true", help="ImageNet weights (resnet18 only)")
    m.add_argument("--batch-size", type=int, default=32)
    m.add_argument("--lr", type=float, default=0.1)
    m.add_argument("--momentum", type=float, default=0.0)

    pr = p.add_argument_group("privacy")
    pr.add_argument("--local-dp", action=argparse.BooleanOptionalAction, default=True,
                    help="level 1: DP-SGD inside each hospital")
    pr.add_argument("--local-noise", type=float, default=1.0, help="DP-SGD noise multiplier")
    pr.add_argument("--local-clip", type=float, default=1.0, help="per-example gradient norm bound")
    pr.add_argument("--local-target-epsilon", type=float, default=None,
                    help="pick the DP-SGD noise to meet this epsilon instead of --local-noise")
    pr.add_argument("--server-dp", action=argparse.BooleanOptionalAction, default=True,
                    help="level 2: clip hospital updates and add noise at the server")
    pr.add_argument("--server-noise", type=float, default=0.05,
                    help="server noise multiplier (see README: hospital-level epsilon needs many hospitals)")
    pr.add_argument("--server-clip", type=float, default=2.0, help="hospital update norm bound")
    pr.add_argument("--server-target-epsilon", type=float, default=None)
    pr.add_argument("--delta", type=float, default=1e-5)

    o = p.add_argument_group("run")
    o.add_argument("--seed", type=int, default=42)
    o.add_argument("--device", default="auto")
    o.add_argument("--out", default="results")
    o.add_argument("--run-name", default=None)
    o.add_argument("--eval-batch-size", type=int, default=256)
    return p.parse_args(argv)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_centralized(args, train, test, model, device, log):
    """Non-private pooled baseline: every image in one place."""
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)
    for epoch in range(1, args.rounds + 1):
        model.train()
        for x, y in loader:
            opt.zero_grad()
            F.cross_entropy(model(x.to(device)), y.to(device)).backward()
            opt.step()
        prob, y, loss = predict(model, test, args.eval_batch_size, device)
        log({"round": epoch, **metrics(prob, y, loss)})
    return {}


def run_federated(args, train, test, model, device, log):
    labels = targets_of(train)
    parts = partition(labels, args.num_clients, args.partition, args.alpha, args.seed)
    per_round = args.clients_per_round or args.num_clients
    sample_rate = per_round / args.num_clients
    hospitals = [
        Hospital(i, Subset(train, idx), copy.deepcopy(model), batch_size=args.batch_size, lr=args.lr,
                 momentum=args.momentum, local_dp=args.local_dp, local_noise=args.local_noise,
                 local_clip=args.local_clip, local_target_epsilon=args.local_target_epsilon,
                 delta=args.delta, max_epochs=args.rounds * args.local_epochs, device=device,
                 seed=args.seed)
        for i, idx in enumerate(parts)
    ]
    server_dp = None
    if args.server_dp:
        z = args.server_noise
        if args.server_target_epsilon is not None:
            z = noise_for_target(args.server_target_epsilon, args.delta, sample_rate, args.rounds)
        server_dp = ServerDP(args.server_clip, z, args.delta, seed=args.seed)

    rng = np.random.default_rng(args.seed)
    for rnd in range(1, args.rounds + 1):
        t0 = time.time()
        chosen = sorted(rng.choice(args.num_clients, per_round, replace=False).tolist())
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        results = [hospitals[i].train_round(state, args.local_epochs) for i in chosen]
        updates = [u for u, _ in results]
        if server_dp is not None:
            agg, norms = server_dp.aggregate(updates, sample_rate)
        else:
            sizes = np.array([hospitals[i].n for i in chosen], dtype=float)
            w = sizes / sizes.sum()
            agg = {k: sum(wi * u[k] for wi, u in zip(w, updates)) for k in updates[0]}
            norms = [math.sqrt(sum(float(t.pow(2).sum()) for t in u.values())) for u in updates]
        new_state = {k: (state[k] + args.server_lr * agg[k]) if k in agg else state[k] for k in state}
        model.load_state_dict(new_state)

        prob, y, loss = predict(model, test, args.eval_batch_size, device)
        log({"round": rnd, "clients": chosen, **metrics(prob, y, loss),
             "train_loss": float(np.mean([l for _, l in results])),
             "update_norm_mean": float(np.mean(norms)),
             "epsilon_local_max": max((h.epsilon() for h in hospitals), default=math.inf),
             "epsilon_server": server_dp.epsilon() if server_dp else math.inf,
             "seconds": round(time.time() - t0, 2)})
    return {
        "hospital_sizes": [h.n for h in hospitals],
        "local_noise_multipliers": [h.noise_multiplier for h in hospitals],
        "epsilon_local_per_hospital": [h.epsilon() for h in hospitals],
        "server_noise_multiplier": server_dp.noise_multiplier if server_dp else 0.0,
        "epsilon_server": server_dp.epsilon() if server_dp else math.inf,
    }


def main(argv=None) -> dict:
    args = parse_args(argv)
    set_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    train, test = load_datasets(args.data_dir, args.image_size, args.test_size, args.seed,
                                args.synthetic, args.synthetic_samples)
    classes = classes_of(train)
    model = build_model(args.arch, len(classes), args.pretrained).to(device)

    name = args.run_name or (f"{args.mode}_{args.partition}"
                             f"_L{'dp' if args.local_dp else 'off'}_S{'dp' if args.server_dp else 'off'}")
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    log_path = out / "metrics.jsonl"
    log_path.write_text("")

    def log(row: dict) -> None:
        with log_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        eps = ""
        if "epsilon_local_max" in row:
            eps = f"  eps_local={row['epsilon_local_max']:.2f}  eps_server={row['epsilon_server']:.2f}"
        print(f"round {row['round']:>3}  acc={row['accuracy']:.4f}  f1={row['macro_f1']:.4f}"
              f"  loss={row['loss']:.4f}{eps}", flush=True)

    runner = run_centralized if args.mode == "centralized" else run_federated
    extra = runner(args, train, test, model, device, log)

    prob, y, loss = predict(model, test, args.eval_batch_size, device)
    summary = {"run": name, "classes": classes, "final": metrics(prob, y, loss),
               "delta": args.delta, **extra}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "classification_report.txt").write_text(report(prob, y, classes))
    save_confusion_matrix(prob, y, classes, out / "confusion_matrix.png")
    torch.save(model.state_dict(), out / "global_model.pt")
    if args.mode == "federated" and args.server_dp and summary["epsilon_server"] > 50:
        print(f"\nNote: the hospital-level epsilon ({summary['epsilon_server']:.0f}) is a weak guarantee. "
              "With only a few hospitals, level-2 noise strong enough to give a small epsilon also "
              "drowns the model update. The patient-level epsilon from level 1 is the meaningful one "
              "here; see the README section 'Reading the two epsilons'.")
    print(f"\nSaved results to {out}")
    return summary


if __name__ == "__main__":
    main()
