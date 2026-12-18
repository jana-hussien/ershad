"""Do events help while the wearer moves? E2's saved predictions, split by motion. No GPU, no retraining:
it reads runs/*.npz (every seed) and a few small files from each cache, so it is fine on the login node.

    python e2_motion.py /data1/$USER/e1_run/results_registered/e2_mnv3s_count_40_norm [--cache DIR]

The paper's motivation is that events are strongest when the scene moves across the sensor and thermal
(4 Hz, blurry) is weakest. If that holds here, the fused models should gain on thermal in the moving
samples even though they gain nothing overall. Two motion measures per test sample:

- rotation: mean |gyro| (rad/s) over the 0.5 s before the sample, from the cache's full IMU stream.
  What the body does; available on the wearable too.
- event rate: events in the 40 ms bin before the sample (the bin the event models see). What the event
  camera actually gets; this is also what a gate could use at run time.

Each is split at its median over the test samples (still / moving), and the top quarter is reported as
"fast". Per state: macro F1 (mean over seeds, same per-zone definition as E2), and paired differences
against thermal and thermal_matched with 95% CIs from the same 10 s block bootstrap as E2 (blocks within
each test recording). "Gain moving - still" is the key column: how much more a model gains on thermal
when moving than when still. A CI above 0 there supports the motion story even if the overall Δ is 0.

Writes motion.md and motion.csv into the results folder.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

CLASSES = ["clear", "person", "furniture", "other"]
N_C = len(CLASSES)
BLOCK = 40          # 10 s at 4 Hz, as E1/E2
BOOT = 1000
IMU_WIN = 0.5       # s of gyro averaged before each sample


def zone_codes(t, p):
    """(n, zones) truth and prediction -> (n, zones) codes for a 4 x 4 confusion matrix per zone."""
    return t * N_C + p


def macro_f1_codes(codes):
    """Per-zone macro F1 (over classes present in truth or prediction, as E1/E2), averaged over zones."""
    out = []
    for z in range(codes.shape[1]):
        cm = np.bincount(codes[:, z], minlength=N_C * N_C).reshape(N_C, N_C)
        tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
        present = (tp + fp + fn) > 0
        out.append(np.mean(2 * tp[present] / np.maximum(2 * tp + fp + fn, 1)[present]))
    return float(np.mean(out))


def read_rows(out):
    """Test rows in the order E2 wrote them: (recording, local sample index), truth (n, 3)."""
    rows = list(csv.DictReader(open(out / "predictions.csv")))
    recs = [r["recording"] for r in rows[::3]]
    local = np.array([int(r["sample"]) for r in rows[::3]])
    truth = np.array([[CLASSES.index(r["truth"]) for r in rows[i:i + 3]] for i in range(0, len(rows), 3)])
    return np.array(recs), local, truth


def fold_order(out, recs):
    runs = sorted((out / "runs").glob("thermal__*__seed*.npz"))
    on_disk = {re.match(r"thermal__(.+)__seed\d+", f.stem).group(1) for f in runs}
    fold_of = [(r if r in on_disk else r.split("_")[0]) for r in recs]
    seeds = sorted({int(re.search(r"seed(\d+)", f.stem).group(1)) for f in runs})
    return list(dict.fromkeys(fold_of)), seeds


def seed_probs(out, model, order, seeds):
    """List over seeds of (n, 3, 4) probabilities, folds concatenated as E2 wrote them; None if missing."""
    res = []
    for s in seeds:
        parts = []
        for f in order:
            fn = out / "runs" / f"{model}__{f}__seed{s}.npz"
            if not fn.exists():
                return None
            parts.append(np.load(fn)["probs"])
        res.append(np.concatenate(parts))
    return res


def motion(cache_root, recs, local, every):
    """Rotation (rad/s) and event count per test row, rebuilt from the cache the same way dataset.py
    selects samples (every Nth, keep.json), so local index i means the same sample as in E2."""
    rot = np.full(len(recs), np.nan)
    evn = np.full(len(recs), np.nan)
    for name in dict.fromkeys(recs):
        d = cache_root / name
        meta = json.loads((d / "meta.json").read_text())
        s = np.load(d / "samples.npz")
        n = meta["samples"]
        sel = np.arange(n) % every == 0
        if (d / "keep.json").exists():
            k = json.loads((d / "keep.json").read_text())
            rel = s["t"] - s["t"][0]
            sel &= (rel >= k.get("start", 0)) & (rel <= k.get("end", np.inf))
        idx = np.flatnonzero(sel)
        mine = np.flatnonzero(recs == name)
        g = idx[local[mine]]
        t = s["t"][g]
        imu = np.load(d / "imu.npz")
        w = np.linalg.norm(imu["gyro"], axis=1)
        cs = np.concatenate([[0], np.cumsum(w)])
        a, b = np.searchsorted(imu["t"], t - IMU_WIN), np.searchsorted(imu["t"], t, side="right")
        rot[mine] = np.where(b > a, (cs[b] - cs[a]) / np.maximum(b - a, 1), np.linalg.norm(s["gyro"][g], axis=1))
        totals = np.zeros(meta["event_bins"], np.int64)
        for f in sorted((d / "events").glob("chunk_*.npz")):
            c = np.load(f)
            first, bins = int(c["first_bin"]), c["bins"]
            totals[first:first + len(bins)] = bins.reshape(len(bins), -1).sum(1, dtype=np.int64)
        evn[mine] = totals[np.clip(s["ev_bin"][g], 0, len(totals) - 1)]
    return rot, evn


def block_draws(recs, local, rng):
    blocks = {}
    for j, (r, i) in enumerate(zip(recs, local)):
        blocks.setdefault(r, {}).setdefault(i // BLOCK, []).append(j)
    per_rec = [[np.array(v) for v in b.values()] for b in blocks.values()]
    return [np.concatenate([blks[k] for blks in per_rec for k in rng.integers(0, len(blks), len(blks))])
            for _ in range(BOOT)]


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    mark = " ✓" if lo > 0 else " ✗" if hi < 0 else ""
    return f"{np.mean(x):+.3f} [{lo:+.3f}, {hi:+.3f}]{mark}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--cache", default="", help="cache folder (default: the one in config.json)")
    args = ap.parse_args()
    out = Path(args.results).expanduser()
    cfg = json.loads((out / "config.json").read_text())
    cache_root = Path(args.cache or cfg["cache"]).expanduser()
    if not cache_root.is_absolute() and not cache_root.exists():
        cache_root = out.parent.parent / cache_root      # results_registered/<run> -> e1_run/<cache>
    ev = cfg["event_input"]

    recs, local, truth = read_rows(out)
    order, seeds = fold_order(out, recs)
    print(f"{out.name}: {len(truth)} test samples, folds {order}, seeds {seeds}, cache {cache_root}", flush=True)

    P = {}
    for m in ["thermal", "thermal_matched", ev] + [m for m in cfg["models"] if m.startswith("e2_")]:
        p = seed_probs(out, m, order, seeds)
        if p is not None:
            P[m] = p
    if ev in P:
        P["late average"] = [(a + b) / 2 for a, b in zip(P["thermal"], P[ev])]
    codes = {m: [zone_codes(truth, p.argmax(-1)) for p in ps] for m, ps in P.items()}
    models = list(codes)

    rot, evn = motion(cache_root, recs, local, cfg.get("every", 1))
    rng = np.random.default_rng(0)
    draws = block_draws(recs, local, rng)

    md = [f"# Motion split: {out.name}", "",
          f"{len(truth)} test samples × 3 zones, seeds {seeds}; event model `{ev}`. Macro F1 as E2 (mean over "
          f"seeds); Δ = paired difference, 95% CI from {BOOT} draws of 10 s blocks within each test recording. "
          "✓ = CI above 0, ✗ = below. 'Gain moving − still' = (model − thermal) when moving minus (model − "
          "thermal) when still.", ""]
    csv_rows = []
    for mname, x, unit in (("rotation", rot, "rad/s, mean |gyro| over 0.5 s"),
                           ("event rate", evn, "events in the 40 ms bin")):
        med, q75 = np.median(x), np.percentile(x, 75)
        states = {"all": np.ones(len(x), bool), "still": x < med, "moving": x >= med, "fast": x >= q75}
        md += [f"## By {mname} ({unit}): median {med:.3g}, top quarter ≥ {q75:.3g}", ""]
        # point estimates and bootstrap distributions: F[m][state] = (point, draws)
        F = {}
        for m in models:
            F[m] = {}
            for st, mask in states.items():
                point = np.mean([macro_f1_codes(c[mask]) for c in codes[m]])
                boot = np.array([np.mean([macro_f1_codes(c[sel[mask[sel]]]) for c in codes[m]]) for sel in draws])
                F[m][st] = (point, boot)
        hdr = "| Model | " + " | ".join(f"F1 {st}" for st in states) + \
              " | Δ thermal, moving | Δ thermal_matched, moving | Gain moving − still |"
        md += [hdr, "|" + "---|" * (len(states) + 4)]
        for m in models:
            cells = [f"{F[m][st][0]:.3f}" for st in states]
            if m == "thermal":
                d_t = d_tm = gain = ""
            else:
                dm = F[m]["moving"][1] - F["thermal"]["moving"][1]
                ds = F[m]["still"][1] - F["thermal"]["still"][1]
                d_t, gain = ci(dm), ci(dm - ds)
                d_tm = ci(F[m]["moving"][1] - F["thermal_matched"]["moving"][1]) \
                    if "thermal_matched" in F and m != "thermal_matched" else ""
            md.append(f"| {m} | " + " | ".join(cells) + f" | {d_t} | {d_tm} | {gain} |")
            csv_rows.append([mname, m] + [f"{F[m][st][0]:.4f}" for st in states])
        if "thermal" in F:
            md += ["", "Δ vs thermal in the fast quarter: " + "; ".join(
                f"{m} {ci(F[m]['fast'][1] - F['thermal']['fast'][1])}" for m in models if m != "thermal"), ""]
        lab = lambda mask: ", ".join(f"{CLASSES[c]} {np.mean(truth[mask] == c):.0%}" for c in range(N_C))
        md += [f"Labels still: {lab(states['still'])}. Moving: {lab(states['moving'])}.", ""]
    md += [f"Rotation and event rate agree on still/moving for "
           f"{np.mean((rot >= np.median(rot)) == (evn >= np.median(evn))):.0%} of samples."]
    (out / "motion.md").write_text("\n".join(md) + "\n")
    with open(out / "motion.csv", "w", newline="") as f:
        csv.writer(f).writerows([["measure", "model", "all", "still", "moving", "fast"]] + csv_rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
