"""E2: the resolution problem. How should 32 x 24 thermal be joined with the native event input?

Plan (experimental_plan/main.tex, E2), keeping fixed the event input (the E1 winner, --event-input,
default fixed_n_200k, at its native size) and the fusion (concat of feature maps), reporting MFLOPs.
Every fusion model: thermal stem (E1's thermal CNN, first 4 layers, 64 x 6 x 8) + an event branch whose
output is placed on the thermal grid (registration.py geometry) + a coverage channel, concat,
conv(129 -> 64), zone head. Only the event side changes:

  e2_shrink_input     events summed onto thermal's 24 x 32 at the input            (EFI-Net)
  e2_learned_down     learned strided convs, total stride 40   (MCFNet's learned resizing, adapted)
  e2_resizer          extra: shrink-at-input sum + learned correction (Talebi & Milanfar 2021)
  e2_msad             event stages joined at 24 x 32, 12 x 16 and 6 x 8              (MSAD)
  e2_common_grid      E1's event CNN to stride 16, fixed area resample onto 6 x 8
  e2_inflate_thermal  extra: thermal enlarged onto the event grid (MCFNet's direction)

References: thermal, thermal_x2, the event input alone, e2_zone_concat (join after zone pooling), and
late average / oracle computed from the thermal and event models. Training recipe, folds, metrics and
bootstrap CIs are E1's (e1_representations.py). README.md lists every number and why.

Usage (from thermal_event/):
    python e2_resolution.py --cache cache --e1-cache e1_cache --out results/e2 --split place
    python e2_resolution.py --cache cache --e1-cache e1_cache --out results/e2 --smoke
    python e2_resolution.py --cache cache --out results/e2_count40 --event-input count_40   # no e1 cache needed
Ablations: --register none | m2dgr_rgbview, --join 12x16. Parallel seeds: --only-seed N, then rerun without.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import dataset
import e1_representations as E1
import e1_e2
from e1_e2 import ZoneNet, area_pool, area_weights, folds, grid_pool, place
from e1_representations import SPECS, TH_S, TH_W, EV_S, EV_W, N_C, N_Z, class_f1, scores
from labels import CLASSES, ZONES

FUSE_HW = (6, 8)            # where every fusion model joins: the thermal CNN's grid after 4 layers
JOIN_LAYERS = 4             # thermal layers before the join: 4 -> 6 x 8 (default), 3 -> 12 x 16 (--join 12x16)
TS_KEYS = {"ts_age_ms", "ts_zubic"}   # time-surface inputs store ages: shrink them by min, not sum


# ---------------------------------------------------------------- building blocks

def cbr(i, o, s=1, k=3):
    """conv + batch norm + ReLU. k = 3 is E1's block (padding 1); k = s > 1 is a non-overlapping
    patch conv (padding 0), used where the stride is not 2."""
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2 if k == 3 else 0, bias=False), nn.BatchNorm2d(o),
                         nn.ReLU(inplace=True))


def stack(ch, widths, strides):
    return nn.Sequential(*[cbr(i, o, s) for i, o, s in zip((ch,) + tuple(widths[:-1]), widths, strides)])


def thermal_stem():
    """E1's thermal CNN, first JOIN_LAYERS layers: 1 x 24 x 32 -> 64 x 6 x 8 (or 64 x 12 x 16)."""
    return stack(1, TH_W[:JOIN_LAYERS], TH_S[:JOIN_LAYERS])


def event_coverage(hw, like):
    """(1, 1, *hw): share of each thermal-view cell that the event camera sees (1 without geometry)."""
    reg = e1_e2._GEOM
    if reg is None:
        return torch.ones((1, 1) + tuple(hw), device=like.device, dtype=like.dtype)
    ones = torch.ones((1, 1) + tuple(reg.event_hw), device=like.device, dtype=like.dtype)
    return place(ones, "event", "thermal", hw)[1]


def join(t, e, e_view):
    """Concat thermal features t with event features e placed on t's grid, plus a coverage channel
    (where the event camera sees nothing the event features are 0; the channel tells "not seen" from
    "nothing moved", so the shared conv need not guess)."""
    if e_view == "thermal":
        cov = event_coverage(t.shape[2:], t)
    else:
        e, cov = place(e, e_view, "thermal", t.shape[2:])
    return torch.cat([t, e, cov.expand(t.shape[0], -1, -1, -1)], 1)


class ConcatFusion(nn.Module):
    """thermal stem (64 x 6 x 8) + an event branch; the event features are placed on the thermal grid,
    concatenated (+ coverage), then conv(129 -> 64) and the zone head over the thermal view's zones.
    The shared conv takes the place of the thermal CNN's fifth layer (64 -> 64, stride 1)."""

    def __init__(self, event_branch, event_view, ev_ch=None):
        super().__init__()
        self.thermal, self.event, self.event_view = thermal_stem(), event_branch, event_view
        ev_ch = ev_ch or EV_W[JOIN_LAYERS - 1]
        self.fuse = cbr(TH_W[JOIN_LAYERS - 1] + ev_ch + 1, TH_W[JOIN_LAYERS])
        # joining at 12 x 16: E1's fourth thermal layer follows the join, so the depth stays 5
        self.after = cbr(TH_W[3], TH_W[4], TH_S[3]) if JOIN_LAYERS == 3 else nn.Identity()
        self.head = nn.Linear(TH_W[4] * 6, N_Z * N_C)

    def forward(self, x):
        th, ev = x[0], x[1:] if len(x) > 2 else x[1]
        f = join(self.thermal(th), self.event(ev), self.event_view)
        return self.head(grid_pool(self.after(self.fuse(f)), "thermal")).view(-1, N_Z, N_C)


def shrink_branch(ch):
    """Events already summed onto thermal's 24 x 32 at the input: the same four layers as the thermal stem."""
    return stack(ch, EV_W[:JOIN_LAYERS], TH_S[:JOIN_LAYERS])


def learned_down_branch(ch):
    """Native events -> total stride 40 with learned convs only: three stride-2 layers (E1's) and one 5 x 5
    stride-5 patch conv. 240 x 320 -> 6 x 8 (M2DGR), 320 x 320 -> 8 x 8 (device). Each output cell is
    then about one thermal 6 x 8 cell of the world, so the fixed placement only corrects the geometry."""
    if JOIN_LAYERS == 3:   # total stride 20 for the 12 x 16 join: 2, 2, then 5 x 5 stride 5
        return nn.Sequential(cbr(ch, EV_W[0], 2), cbr(EV_W[0], EV_W[1], 2), cbr(EV_W[1], EV_W[2], 5, 5))
    return nn.Sequential(cbr(ch, EV_W[0], 2), cbr(EV_W[0], EV_W[1], 2), cbr(EV_W[1], EV_W[2], 2),
                         cbr(EV_W[2], EV_W[3], 5, 5))


def common_grid_branch(ch):
    """E1's event CNN, first four layers (stride 16: 240 x 320 -> 15 x 20); the fixed placement then does
    the rest of the size reduction (area mean over each thermal cell's footprint) as well as the geometry."""
    return stack(ch, EV_W[:JOIN_LAYERS], EV_S[:JOIN_LAYERS])


class Resizer(nn.Module):
    """Talebi & Milanfar (ICCV 2021) learned resizer, onto thermal's 24 x 32: a fixed resize of the input
    (here the registered sum, as in shrink_input) plus a learned correction computed at full resolution:
    conv 7x7 -> LeakyReLU -> conv 1x1 -> BN -> resize -> r residual blocks -> conv 3x3 -> BN, added to the
    fixed resize. n = 16 filters and r = 1 block (the paper's small setting)."""

    def __init__(self, ch, n=16, r=1):
        super().__init__()
        self.pre = nn.Sequential(nn.Conv2d(ch, n, 7, padding=3), nn.LeakyReLU(0.2), nn.Conv2d(n, n, 1),
                                 nn.BatchNorm2d(n))
        self.res = nn.ModuleList(nn.Sequential(nn.Conv2d(n, n, 3, padding=1, bias=False), nn.BatchNorm2d(n),
                                               nn.LeakyReLU(0.2), nn.Conv2d(n, n, 3, padding=1, bias=False),
                                               nn.BatchNorm2d(n)) for _ in range(r))
        self.out = nn.Sequential(nn.Conv2d(n, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch))

    def forward(self, x):
        base, ev = x
        h, _ = place(self.pre(ev), "event", "thermal", base.shape[2:])
        for blk in self.res:
            h = h + blk(h)
        return base + self.out(h)


class MSADFusion(nn.Module):
    """Fuse where sizes match (MSAD). Event stages are sized so their cells match thermal's at each stage,
    and are placed and concatenated (+ coverage) into the thermal stream there:

      thermal                       events (native)
      t1 16 @ 24x32  <-- join --    e2 16, stride 10   (e1 s2; e2 5x5 s5)
      t2 32 @ 12x16
      t3 64 @ 12x16  <-- join --    e4 64, stride 20   (e3 s2; e4 s1)
      t4 64 @  6x8   <-- join --    e5 64, stride 40   (e5 s2)
      fuse conv(129 -> 64), zone head (as ConcatFusion)

    One-way (events into the thermal stream), like MSAD's crossing feature-level fusion into one stream."""

    def __init__(self, ch):
        super().__init__()
        w = TH_W
        self.t1, self.t2 = cbr(1, w[0], 1), cbr(w[0] + EV_W[0] + 1, w[1], 2)
        self.t3, self.t4 = cbr(w[1], w[2], 1), cbr(w[2] + EV_W[3] + 1, w[3], 2)
        self.e1, self.e2 = cbr(ch, EV_W[0], 2), cbr(EV_W[0], EV_W[0], 5, 5)
        self.e3, self.e4, self.e5 = cbr(EV_W[0], EV_W[1], 2), cbr(EV_W[1], EV_W[3], 1), cbr(EV_W[3], EV_W[3], 2)
        self.fuse = cbr(w[3] + EV_W[3] + 1, w[4])
        self.head = nn.Linear(w[4] * 6, N_Z * N_C)

    def forward(self, x):
        th, ev = x
        e2 = self.e2(self.e1(ev))
        e4 = self.e4(self.e3(e2))
        e5 = self.e5(e4)
        t = self.t2(join(self.t1(th), e2, "event"))
        t = self.t4(join(self.t3(t), e4, "event"))
        return self.head(grid_pool(self.fuse(join(t, e5, "event")), "thermal")).view(-1, N_Z, N_C)


class InflateThermal(nn.Module):
    """The other direction (MCFNet's): thermal enlarged onto the event camera's native grid (fixed bilinear
    placement; the extra pixels are interpolated), then both go through E1's event-CNN layers (stride 16),
    concat (+ thermal coverage) -> conv(129 -> 64) -> zone head over the event view's zones. Costly by
    design: every layer runs at event resolution."""

    def __init__(self, ch):
        super().__init__()
        self.thermal, self.event = stack(1, EV_W[:4], EV_S[:4]), stack(ch, EV_W[:4], EV_S[:4])
        self.fuse = cbr(2 * EV_W[3] + 1, EV_W[3])
        self.head = nn.Linear(EV_W[3] * 6, N_Z * N_C)

    def forward(self, x):
        th, ev = x
        big, cov = place(th, "thermal", "event", ev.shape[2:])
        fe = self.event(ev)
        f = torch.cat([self.thermal(big), fe, area_pool(cov, fe.shape[2:]).expand(fe.shape[0], -1, -1, -1)], 1)
        return self.head(grid_pool(self.fuse(f), "event")).view(-1, N_Z, N_C)


# ---------------------------------------------------------------- MobileNetV3 event branch (--event-net mnv3)
# Rawan's E1 network (MobileNetV3-Small, ImageNet weights, input count_norm_3ch) as the event side. It is
# itself a learned downsampler (stride 32), so with it "learned downsampling" and "common grid" collapse
# into one model (its last map placed on thermal's 6 x 8), and "shrink at input" does not apply (a
# 24 x 32 input would vanish at stride 32). Kept: that model, MSAD (its stride 8 / 16 / 32 stages joined
# at 24 x 32 / 12 x 16 / 6 x 8) and zone concat.

def mnv3_features():
    return E1.MobileNetZone().features


class MNV3Place(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = mnv3_features()                        # 576 channels, stride 32 (8 x 10 on M2DGR)

    def forward(self, x):
        return self.f(x)


class MNV3MSAD(nn.Module):
    """MSAD with MobileNetV3's stages: stride 8 (24 ch, 30 x 40) -> thermal 24 x 32; stride 16 (48 ch,
    15 x 20) -> 12 x 16; stride 32 (576 ch, 8 x 10) -> 6 x 8. Each placed on thermal's grid + coverage."""

    def __init__(self):
        super().__init__()
        f = mnv3_features()
        self.s8, self.s16, self.s32 = f[:4], f[4:9], f[9:]
        w = TH_W
        self.t1, self.t2 = cbr(1, w[0], 1), cbr(w[0] + 24 + 1, w[1], 2)
        self.t3, self.t4 = cbr(w[1], w[2], 1), cbr(w[2] + 48 + 1, w[3], 2)
        self.fuse = cbr(w[3] + 576 + 1, w[4])
        self.head = nn.Linear(w[4] * 6, N_Z * N_C)

    def forward(self, x):
        th, ev = x
        e8 = self.s8(ev); e16 = self.s16(e8); e32 = self.s32(e16)
        t = self.t2(join(self.t1(th), e8, "event"))
        t = self.t4(join(self.t3(t), e16, "event"))
        return self.head(grid_pool(self.fuse(join(t, e32, "event")), "thermal")).view(-1, N_Z, N_C)


# thermal-only controls with the fusion models' parameter count: ~200 k (E1 CNN fusion), ~1.1 M (MobileNetV3)
TH_MATCHED = {"zonenet": (23, 45, 90, 90, 90), "mnv3": (53, 106, 211, 211, 211)}


# ---------------------------------------------------------------- inputs

_SHRINK = {}


def shrink_np(x, rec, keys, out_hw=(24, 32)):
    """Raw event input (n, C, h, w) -> (n, C, 24, 32) on the thermal view: each thermal pixel gets the
    events that fell on its patch of the world (sum over its footprint, from the registration; an exact
    block sum without it). Time-surface ages take the footprint's minimum (most recent change), since a
    sum of ages means nothing; thermal pixels the event camera does not see stay empty."""
    import scipy.sparse as sp
    n, c, h, w = x.shape
    reg = rec.get("reg")
    key = (reg.key if reg is not None else None, h, w)
    if key not in _SHRINK:
        if reg is None:
            wr = area_weights(h, out_hw[0], "cpu", torch.float64).numpy() * (h / out_hw[0])
            wc = area_weights(w, out_hw[1], "cpu", torch.float64).numpy() * (w / out_hw[1])
            M = sp.csr_matrix(sp.kron(sp.csr_matrix(wr), sp.csr_matrix(wc)))
        else:
            M = reg.area_matrix("event", (h, w), "thermal", out_hw)
        _SHRINK[key] = M.astype(np.float32)
    M = _SHRINK[key]
    flat = x.reshape(n * c, h * w)
    if set(keys) & TS_KEYS:
        empty = np.iinfo(x.dtype).max if np.issubdtype(x.dtype, np.integer) else np.inf
        out = np.full((n * c, M.shape[0]), empty, x.dtype)
        rows = np.flatnonzero(np.diff(M.indptr) > 0)
        g = flat[:, M.indices]
        red = np.minimum.reduceat(g, M.indptr[rows], axis=1)
        out[:, rows] = red
    else:
        out = (M @ flat.astype(np.float32).T).T
    return out.reshape(n, c, *out_hw)


def register(event_input, event_net="zonenet"):
    """Add the E2 models to E1's SPECS so E1's train_predict / cost / batches handle them unchanged."""
    if event_input not in SPECS:
        raise SystemExit(f"unknown --event-input {event_input}; choose an E1 input from {list(SPECS)}")
    base = SPECS[event_input]
    w = TH_MATCHED[event_net]
    E1.spec("thermal_matched", "reference", lambda: ZoneNet(1, w, TH_S, view="thermal"), E1.thermal_raw,
            E1.same, f"1 × 24 × 32 (widths {', '.join(map(str, w))})", "40 ms cache")
    if event_net == "mnv3":
        if not isinstance(base["net"](), E1.MobileNetZone):
            raise SystemExit("--event-net mnv3 needs a MobileNetV3 input, e.g. --event-input mnv3s_count_40_norm")
        both = lambda rec, idx, rng: (E1.thermal_raw(rec, idx, rng), base["build"](rec, idx, rng))
        prep = lambda x: (x[0].float(), base["prep"](x[1]))
        shp, src = base["shape"], base["source"]
        for name, net in (("e2_zone_concat", lambda: E1.Hybrid(E1.MobileNetZone())),
                          ("e2_mnv3_place", lambda: ConcatFusion(MNV3Place(), "event", ev_ch=576)),
                          ("e2_mnv3_msad", MNV3MSAD)):
            E1.spec(name, "reference" if name == "e2_zone_concat" else "E2", net, both, prep, f"thermal + {shp}", src)
            E1.E1_KEYS[name] = []
        return [event_input, "thermal", "thermal_x2", "thermal_matched", "e2_zone_concat", "e2_mnv3_place",
                "e2_mnv3_msad"]
    if base["graph"] or not isinstance(base["net"](), ZoneNet):
        raise SystemExit(f"{event_input} is not an image input; E2 needs a CNN input (E1's winners are)")
    ch = base["net"]().features[0][0].in_channels
    keys = E1.E1_KEYS.get(event_input, [])
    th = E1.thermal_raw
    both = lambda rec, idx, rng: (th(rec, idx, rng), base["build"](rec, idx, rng))
    shrunk = lambda rec, idx, rng: (th(rec, idx, rng), shrink_np(base["build"](rec, idx, rng), rec, keys))

    def resized(rec, idx, rng):
        ev = base["build"](rec, idx, rng)
        return th(rec, idx, rng), shrink_np(ev, rec, keys), ev

    prep = lambda x: (x[0].float(),) + tuple(base["prep"](v) for v in x[1:])
    src, shp = base["source"], base["shape"]
    for name, net, build, shape in (
            ("e2_shrink_input", lambda: ConcatFusion(shrink_branch(ch), "thermal"), shrunk, f"thermal + {ch} × 24 × 32"),
            ("e2_learned_down", lambda: ConcatFusion(learned_down_branch(ch), "event"), both, f"thermal + {shp}"),
            ("e2_resizer", lambda: ConcatFusion(nn.Sequential(Resizer(ch), shrink_branch(ch)), "thermal"), resized,
             f"thermal + {shp}"),
            ("e2_msad", lambda: MSADFusion(ch), both, f"thermal + {shp}"),
            ("e2_common_grid", lambda: ConcatFusion(common_grid_branch(ch), "event"), both, f"thermal + {shp}"),
            ("e2_inflate_thermal", lambda: InflateThermal(ch), both, f"thermal → event grid + {shp}"),
            ("e2_zone_concat", lambda: E1.Hybrid(base["net"]()), both, f"thermal + {shp}")):
        E1.spec(name, "reference" if name == "e2_zone_concat" else "E2", net, build, prep, shape, src)
        E1.E1_KEYS[name] = keys
    return [event_input, "thermal", "thermal_x2", "thermal_matched", "e2_zone_concat", "e2_shrink_input", "e2_learned_down",
            "e2_resizer", "e2_msad", "e2_common_grid", "e2_inflate_thermal"]


# ---------------------------------------------------------------- report

def report(out, recs, models, ev_name, t, P, rows_all, groups, costs, args, seeds_done, device, split_note):
    rng = np.random.default_rng(0)
    draws = E1.block_draws(groups, np.array([i for _, i in rows_all]), rng)
    preds = {m: [p.argmax(-1) for p in P[m]] for m in models}
    preds["majority"] = [P["__majority"]] * seeds_done
    if "thermal" in P and ev_name in P:
        preds["late average"] = [((a + b) / 2).argmax(-1) for a, b in zip(P["thermal"], P[ev_name])]
        # oracle: per zone, the thermal model's answer if it is right, else the event model's
        preds["oracle"] = [np.where(a.argmax(-1) == t, a.argmax(-1), b.argmax(-1))
                           for a, b in zip(P["thermal"], P[ev_name])]
    order = ["majority", "thermal", "thermal_x2", "thermal_matched", ev_name, "late average", "oracle", "e2_zone_concat",
             "e2_shrink_input", "e2_learned_down", "e2_resizer", "e2_msad", "e2_common_grid", "e2_inflate_thermal",
             "e2_mnv3_place", "e2_mnv3_msad"]
    order = [m for m in order if m in preds]
    res, boots = {}, {}
    for m in order:
        res[m], boots[m] = E1.summarize(t, preds[m], draws)

    def delta(m, ref):
        if ref not in boots or m == ref or m in ("majority", "oracle"):
            return ""
        d = np.array(boots[m]) - np.array(boots[ref])
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        mark = " ✓" if lo > 0 else " ✗" if hi < 0 else ""
        return f"{res[m]['macro_f1'][0] - res[ref]['macro_f1'][0]:+.3f} [{lo:+.3f}, {hi:+.3f}]{mark}"

    cost_of = dict(costs)
    if "thermal" in costs and ev_name in costs:
        cost_of["late average"] = tuple(a + b for a, b in zip(costs["thermal"], costs[ev_name]))
    fmt = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    pct = lambda v: f"{100 * v[0]:.1f}% [{100 * v[1]:.1f}, {100 * v[2]:.1f}]"
    rec_list = ", ".join(f"{r['name']} ({len(r['y'])})" for r in recs)   # (nested same quotes need Python 3.12)
    md = ["# E2: the resolution problem", "",
          f"Event input (fixed, E1 winner): `{ev_name}`, at its native size. Fusion (fixed): event features placed "
          f"on thermal's {FUSE_HW[0]} × {FUSE_HW[1]} grid, concat (+ coverage), conv(129 → 64), the zone head.",
          f"Recordings: {rec_list}; {len(t)} test samples × 3 zones. "
          f"Split: {split_note}. Seeds finished: {seeds_done} of {args.seeds}; {args.epochs} epochs; device {device}. "
          f"Registration: {args.register}; flips: {'on' if E1.FLIP else 'off'}; join at {args.join}.",
          f"Brackets: 95% CI from resampling 10 s blocks within each test recording ({E1.BOOT} draws). "
          "Δ columns are paired differences in macro F1: ✓ = CI above 0, ✗ = CI below 0.", "",
          "| Model | Network input | Macro F1 (main) | Δ vs thermal | Δ vs zone concat | Zones correct | "
          "Missed obstacles | Params | MFLOPs | CPU ms |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m in order:
        p, fl, ms = cost_of.get(m, (0, 0, 0))
        shp = SPECS[m]["shape"] if m in SPECS else "—"
        cst = f"{p:,} | {fl:.1f} | {ms:.2f}" if m in cost_of else "— | — | —"
        md.append(f"| {m} | {shp} | {fmt(res[m]['macro_f1'])} | {delta(m, 'thermal')} | "
                  f"{delta(m, 'e2_zone_concat')} | {pct(res[m]['zones_correct'])} | {pct(res[m]['missed'])} | {cst} |")
    md += ["", "Oracle = per zone, right if either the thermal or the event model is right (ceiling for any "
           "fusion of the two). Late average costs both models. MFLOPs = 2 × multiply-adds; CPU ms = one "
           "update at batch 1 on one thread, not counting building the input from events.", ""]

    md += ["## F1 per class", "", "| Model | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * N_C]
    per_class = []
    for m in order:
        f = [np.nanmean([class_f1(t.ravel(), p.ravel(), c) for p in preds[m]]) for c in range(N_C)]
        per_class.append([m] + f)
        md.append(f"| {m} | " + " | ".join(f"{v:.3f}" for v in f) + " |")
    names = sorted(set(groups), key=list(groups).index)
    md += ["", "## Macro F1 per test fold", "", "| Model | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    per_fold = []
    for m in order:
        v = [np.mean([scores(t[groups == g], p[groups == g])["macro_f1"] for p in preds[m]]) for g in names]
        per_fold.append([m] + v)
        md.append(f"| {m} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
    counts = np.bincount(t.ravel(), minlength=N_C)
    md += ["", "Test labels (all zones): " + ", ".join(f"{c} {n} ({n / counts.sum():.0%})" for c, n in zip(CLASSES, counts))]
    (out / "summary.md").write_text("\n".join(md) + "\n")

    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "macro_f1", "f1_lo", "f1_hi", "zones_correct", "zc_lo", "zc_hi", "missed", "missed_lo",
                    "missed_hi", "params", "mflops", "cpu_ms"])
        for m in order:
            w.writerow([m] + [f"{v:.4f}" for k in ("macro_f1", "zones_correct", "missed") for v in res[m][k]] +
                       list(cost_of.get(m, ("", "", ""))))
    for fname, hdr, rows in (("per_class.csv", ["model"] + list(CLASSES), per_class),
                             ("per_fold.csv", ["model"] + names, per_fold)):
        with open(out / fname, "w", newline="") as f:
            csv.writer(f).writerows([hdr] + [[r[0]] + [f"{v:.4f}" for v in r[1:]] for r in rows])
    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recording", "sample", "zone", "truth"] + [f"pred_{m}" for m in order])
        for j, (rec, i) in enumerate(rows_all):
            for z, zone in enumerate(ZONES):
                w.writerow([rec, i, zone, CLASSES[t[j, z]]] + [CLASSES[preds[m][0][j, z]] for m in order])
    print("\n".join(md), flush=True)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--e1-cache", default="", help="needed unless --event-input comes from the 40 ms cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--event-input", default="fixed_n_200k", help="the E1 winner (fixed for E2)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--split", choices=("recording", "blocks", "place"), default="recording")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--models", default="all", help="comma-separated subset of the E2 models, or 'all'")
    ap.add_argument("--recordings", default="")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="1 seed, 1 epoch, 24 samples per recording")
    ap.add_argument("--event-net", choices=("zonenet", "mnv3"), default="zonenet",
                    help="event network: E1's CNN layers, or Rawan's MobileNetV3-Small (then --event-input "
                    "defaults to mnv3s_count_40_norm)")
    ap.add_argument("--join", choices=("6x8", "12x16"), default="6x8",
                    help="where the single-join models join (ablation; MSAD and inflate_thermal are unchanged)")
    ap.add_argument("--only-seed", type=int, default=-1,
                    help="train just this seed (for parallel jobs); a later run without it reports all seeds")
    ap.add_argument("--flip", choices=("auto", "on", "off"), default="auto",
                    help="left/right mirroring in training; auto = off when registered (as in E1)")
    ap.add_argument("--register", default="m2dgr", help="registration.py rig: 'm2dgr' (full thermal view, "
                    "SURA-style zones), 'm2dgr_rgbview' (cut to the label camera's view) or 'none' (old setup)")
    args = ap.parse_args()
    if args.smoke:
        args.seeds, args.epochs, args.max_samples = 1, 1, args.max_samples or 24
    global JOIN_LAYERS
    JOIN_LAYERS = 3 if args.join == "12x16" else 4
    if args.event_net == "mnv3" and args.event_input == "fixed_n_200k":
        args.event_input = "mnv3s_count_40_norm"
    all_models = register(args.event_input, args.event_net)
    models = all_models if args.models == "all" else [m for m in all_models if m in args.models.split(",")]
    if SPECS[args.event_input]["source"] == "bag" and not args.e1_cache:
        raise SystemExit(f"{args.event_input} is built from the bags: pass --e1-cache")
    out = Path(args.out).expanduser()
    (out / "runs").mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    recs = E1.load(args)
    E1.FLIP = args.flip == "on" or (args.flip == "auto" and recs[0]["reg"] is None)
    width = recs[0]["events"].shape[-1]
    fold_list = list(folds(recs, args.split))
    split_note = ("hold out one place type at a time (" + ", ".join(n for n, _, _ in fold_list) + ")"
                  if args.split == "place" else
                  "leave one recording out" if args.split == "recording" and len(recs) > 1 else
                  "5 held-out time blocks per recording, 1 s gap (seen places)")
    print(f"{len(recs)} recordings: " + ", ".join(f"{r['name']} ({len(r['y'])})" for r in recs) +
          f"; {len(fold_list)} folds; models {models}; device {device}", flush=True)
    (out / "config.json").write_text(json.dumps(vars(args) | {"models": models, "device": device}, indent=1))

    t = np.concatenate([np.stack([recs[r]["y"][i] for r, i in te]) for _, _, te in fold_list])
    groups = np.array([name for name, _, te in fold_list for _ in te])
    rows_all = [(recs[r]["name"], i) for _, _, te in fold_list for r, i in te]
    major = []
    for _, tr, te in fold_list:
        ytr = np.stack([recs[r]["y"][i] for r, i in tr])
        major.append(np.tile([np.bincount(ytr[:, z], minlength=N_C).argmax() for z in range(N_Z)], (len(te), 1)))
    E1.need_e1(recs, models, args.e1_cache)  # every E2 model uses the same one event input
    costs, P = {}, {m: [] for m in models}
    seeds = [args.only_seed] if args.only_seed >= 0 else range(args.seeds)
    for seed in seeds:  # seed outermost: every finished seed is a complete result
        for m in models:
            if m not in costs:
                costs[m] = E1.cost(m, recs)
            parts = []
            for name, tr, te in fold_list:
                f = out / "runs" / f"{m}__{name}__seed{seed}.npz"
                if f.exists():
                    prob = np.load(f)["probs"]
                else:
                    t0 = time.time()
                    prob, _, _ = E1.train_predict(recs, m, tr, te, seed, device, args.epochs, width)
                    np.savez(f, probs=prob)
                    print(f"seed {seed} {m:>16s} test {name}: {time.time() - t0:.0f} s", flush=True)
                parts.append(prob)
            P[m].append(np.concatenate(parts))
        P["__majority"] = np.concatenate(major)
        if args.only_seed < 0:
            report(out, recs, models, args.event_input, t, P, rows_all, groups, costs, args, seed + 1, device, split_note)
        del P["__majority"]
    if args.smoke:
        print("\nSMOKE TEST PASSED: every E2 model trained, predicted and was reported.")


if __name__ == "__main__":
    main()
