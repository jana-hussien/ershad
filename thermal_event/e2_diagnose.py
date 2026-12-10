"""Do events carry information thermal lacks, and does fusion use it? Runs on saved E2 predictions only
(no GPU, no data loading), so it is fine on the login node:

    python e2_diagnose.py /data1/$USER/e1_run/results_registered/e2_fixed_n_200k [--event fixed_n_200k]

1. Complementarity, per class: when thermal is wrong on a zone, how often is the event model right,
   against how often it would be right by chance (its accuracy on that true class overall). If events
   were just noise the two match; real extra information shows as "right when thermal is wrong" above
   chance.
2. Learned combination (stacking): a small logistic regression on the two models' output
   probabilities, trained on the other places and tested on the held-out one (same folds as E2). Compared
   with the same regression on thermal's probabilities alone, so recalibration is not mistaken for
   information. If thermal + events beats thermal alone here, the event outputs carry usable extra
   information and the fused networks are failing to use it; if not, the events add little that a
   decision-level combination can find.
3. How thermal-like each fusion model is: the share of zones where it gives the same answer as thermal,
   and as the event model.
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

CLASSES = ["clear", "person", "furniture", "other"]
N_C = len(CLASSES)


def macro_f1(t, p):
    f = []
    for c in range(N_C):
        tp = ((p == c) & (t == c)).sum(); fp = ((p == c) & (t != c)).sum(); fn = ((p != c) & (t == c)).sum()
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def load(out, models):
    rows = list(csv.DictReader(open(out / "predictions.csv")))
    recs = [r["recording"] for r in rows[::3]]
    truth = np.array([[CLASSES.index(r["truth"]) for r in rows[i:i + 3]] for i in range(0, len(rows), 3)])
    preds = {m: np.array([[CLASSES.index(r[f"pred_{m}"]) for r in rows[i:i + 3]] for i in range(0, len(rows), 3)])
             for m in models if f"pred_{m}" in rows[0]}
    runs = sorted((out / "runs").glob("thermal__*__seed*.npz"))
    folds_on_disk = {re.match(r"thermal__(.+)__seed\d+", f.stem).group(1) for f in runs}
    fold_of = [(r if r in folds_on_disk else r.split("_")[0]) for r in recs]
    order = list(dict.fromkeys(fold_of))
    seeds = sorted({int(re.search(r"seed(\d+)", f.stem).group(1)) for f in runs})
    return truth, np.array(fold_of), order, seeds, preds


def probs(out, model, order, seeds):
    """Seed-averaged probabilities (n, 3, 4), folds concatenated in the order E2 wrote them."""
    per_seed = []
    for s in seeds:
        parts = []
        for f in order:
            fn = out / "runs" / f"{model}__{f}__seed{s}.npz"
            if not fn.exists():
                return None
            parts.append(np.load(fn)["probs"])
        per_seed.append(np.concatenate(parts))
    return np.mean(per_seed, 0)


def fit_lr(X, y, w, steps=400, lr=0.1, l2=1e-3):
    """Multinomial logistic regression, class-weighted, plain gradient descent on standardised features."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    W = np.zeros((X.shape[1], N_C)); b = np.zeros(N_C)
    Y = np.eye(N_C)[y]
    for _ in range(steps):
        z = Xs @ W + b
        z -= z.max(1, keepdims=True)
        P = np.exp(z); P /= P.sum(1, keepdims=True)
        G = (P - Y) * w[:, None] / w.sum()
        W -= lr * (Xs.T @ G + l2 * W); b -= lr * G.sum(0)
    return lambda Z: (((Z - mu) / sd) @ W + b).argmax(1)


def stack(feats, truth, folds, order):
    """Leave-one-place-out stacking, one regression per zone position; returns (n, 3) predictions."""
    pred = np.zeros_like(truth)
    for f in order:
        tr, te = folds != f, folds == f
        for z in range(3):
            X = feats[:, z].reshape(len(feats), -1)
            y = truth[:, z]
            cnt = np.bincount(y[tr], minlength=N_C).astype(float)
            w = (cnt.sum() / np.maximum(cnt, 1) / N_C)[y[tr]]          # balanced classes, as E2's training
            pred[te, z] = fit_lr(X[tr], y[tr], w)(X[te])
    return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--event", default="", help="event-only model name (default: read from config.json)")
    args = ap.parse_args()
    out = Path(args.results).expanduser()
    import json
    cfg = json.loads((out / "config.json").read_text())
    ev = args.event or cfg["event_input"]
    fused = [m for m in cfg["models"] if m.startswith("e2_")]
    truth, folds, order, seeds, preds = load(out, ["thermal", "thermal_x2", ev] + fused)
    print(f"{out.name}: {len(truth)} samples x 3 zones, folds {order}, seeds {seeds}\n")

    pt, pe = preds["thermal"], preds[ev]
    print("1. When thermal is wrong, is the event model right more often than chance?")
    print(f"   {'true class':10s} {'zones':>6s} {'thermal wrong':>14s} {'events right | thermal wrong':>29s} {'events right overall (chance)':>30s}")
    for c in range(N_C):
        m = truth == c
        tw = m & (pt != c)
        if m.sum() == 0:
            continue
        print(f"   {CLASSES[c]:10s} {m.sum():6d} {tw.sum():14d} {np.mean(pe[tw] == c) if tw.any() else float('nan'):29.3f} "
              f"{np.mean(pe[m] == c):30.3f}")
    print()

    P_t, P_e = probs(out, "thermal", order, seeds), probs(out, ev, order, seeds)
    if P_t is None or P_e is None:
        print("2. (skipped: run files for thermal or the event model are missing)")
    else:
        print("2. Learned combination of the two models' outputs (leave-one-place-out, seed-averaged probabilities)")
        logit = lambda P: np.log(np.clip(P, 1e-6, 1))
        p_th = stack(logit(P_t), truth, folds, order)
        p_both = stack(np.concatenate([logit(P_t), logit(P_e)], -1), truth, folds, order)
        f_th, f_both = macro_f1(truth.ravel(), p_th.ravel()), macro_f1(truth.ravel(), p_both.ravel())
        rng = np.random.default_rng(0)
        idx = np.arange(len(truth)); d = []
        for _ in range(1000):          # simple sample bootstrap for the paired difference
            b = rng.choice(idx, len(idx))
            d.append(macro_f1(truth[b].ravel(), p_both[b].ravel()) - macro_f1(truth[b].ravel(), p_th[b].ravel()))
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"   thermal outputs only:      macro F1 {f_th:.3f}")
        print(f"   thermal + event outputs:   macro F1 {f_both:.3f}   difference {f_both - f_th:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print("   (sample bootstrap, so the interval is narrower than E2's 10 s blocks; read it as a rough check)")
        for c in range(N_C):
            ft = np.mean([2 * ((p_th == c) & (truth == c)).sum() / max(1, (p_th == c).sum() + (truth == c).sum())])
            fb = np.mean([2 * ((p_both == c) & (truth == c)).sum() / max(1, (p_both == c).sum() + (truth == c).sum())])
            print(f"     {CLASSES[c]:10s} F1 thermal-only {ft:.3f}  with events {fb:.3f}  ({fb - ft:+.3f})")
    print()

    print("3. How much each fusion model just copies thermal (share of zones with the same answer)")
    print(f"   {'model':20s} {'same as thermal':>16s} {'same as events':>15s} {'macro F1':>9s}")
    for m in fused:
        if m in preds:
            p = preds[m]
            print(f"   {m:20s} {np.mean(p == pt):16.3f} {np.mean(p == pe):15.3f} {macro_f1(truth.ravel(), p.ravel()):9.3f}")
    print(f"   {'(events vs thermal)':20s} {np.mean(pe == pt):16.3f}")
    if "thermal_x2" in preds:
        print(f"   {'(thermal_x2, baseline)':20s} {np.mean(preds['thermal_x2'] == pt):16.3f}   <- two thermal-only models agree this often")
    print("\nNote: predictions.csv holds seed 0's answers; parts 1 and 3 use seed 0, part 2 averages all seeds.")


if __name__ == "__main__":
    main()
