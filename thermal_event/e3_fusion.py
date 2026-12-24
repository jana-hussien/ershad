"""E3: the fusion method. Which way of combining thermal and events (early, mid, late) gives the most
gain for its compute?

Plan (experimental_plan/main.tex, E3): the event input (E1's winner) and the way events are brought to
thermal's size (E2's winner) stay fixed; only the fusion changes. Reported: macro F1 against MFLOPs.

    early   e3_early               stack both inputs on one grid, one CNN
    mid     e3_mid_concat          concat at E2's join (this IS the E2 winner, unchanged: the anchor)
            e3_mid_add             add (events projected to thermal's channels)
            e3_mid_scalar_gate     t + a * e, one learned scalar a per join             (Melcarne, eq. 3)
            e3_mid_channel_gate    SE gate on each sensor, gated maps summed            (Li, CSF, eq. 8)
            e3_mid_attention       mul&add + bidirectional cross-self-attention + AdaIN (Cao, CAFR, eqs. 4-9)
    late    late average           mean of the thermal and event models' probabilities (no training)
            e3_late_blend          K p_thermal + (1 - K) p_event, K inferred from thermal (Thermal-Gyro, eq. 2)

Papers (checked against the PDFs, Dec 2026; what we changed for our setup is in each class's docstring):
  Melcarne & Dugelay, "Fusing Thermal and Event Data for Visible Spectrum Image Reconstruction",
      EURECOM publication 8539, https://www.eurecom.eu/en/publication/8539
  Li et al., "Efficient Event-Based Semantic Segmentation via Exploiting Frame-Event Fusion: A Hybrid
      Neural Network Approach", AAAI 2025, https://doi.org/10.1609/aaai.v39i17.34013
  Cao et al., "Embracing Events and Frames with Hierarchical Feature Refinement Network for Object
      Detection" (CAFR module), ECCV 2024, https://arxiv.org/abs/2407.12582,
      code https://github.com/HuCaoFighting/FRN (retinanet/fusion.py, Attention.py, AdaIN.py)
  Mohsen & Safa, "Deep Fusion of Ultra-Low-Resolution Thermal Camera and Gyroscope Data for
      Lighting-Robust and Compute-Efficient Rotational Odometry", 2025, https://arxiv.org/abs/2506.12536
Early, concat, add and late average are standard baselines (no single source).

References: thermal, thermal_matched (E2's size-matched thermal control), the event input alone, majority,
oracle. Training recipe, folds, metrics and CIs are E1's; the building blocks and inputs are E2's
(e2_resolution.py), so a fused model differs from E2's winner only in the fusion operator.

The mid-fusion operator is applied at every join the E2 winner has: one for the single-join approaches,
three for MSAD. Every operator sees the coverage channel (share of each cell the event camera sees).

>>> The winners are placeholders until E1 (registered rerun) and E2 are in. Plug them in at
>>> "PLUG IN THE WINNERS" below (or pass --event-input / --e2-approach / --event-net), then set
>>> WINNERS_CONFIRMED = True. Until then every summary is stamped "PLACEHOLDER WINNERS".

Usage (from thermal_event/, next to e2_resolution.py):
    python e3_fusion.py --cache cache --e1-cache e1_cache --out results/e3 --split place
    python e3_fusion.py --cache cache --e1-cache e1_cache --out results/e3 --smoke
Parallel seeds: --only-seed N per job, then rerun without it to report all seeds.

Added by Rawan (with Claude), Dec 2026. Written on top of Jana's e2_resolution.py (commit 0bc11c6).
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import e1_representations as E1
import e2_resolution as E2
from e1_e2 import ZoneNet, area_pool, folds, grid_pool, place
from e1_representations import SPECS, TH_S, TH_W, EV_S, EV_W, N_C, N_Z, class_f1, scores
from labels import CLASSES, ZONES

# ============================== PLUG IN THE WINNERS ==============================
# E1 winner: the event input, a name from e1_representations.SPECS (e.g. count_40_norm, fixed_n_200k,
#            mnv3s_count_40_norm). Placeholder = Rawan's best unregistered E1 CNN input.
E1_WINNER = "count_40_norm"
# E2 winner: how event features reach thermal's grid. One of E2_APPROACHES below, i.e. the E2 model name
#            without "e2_" (e2_common_grid -> "common_grid"). Placeholder = the simplest single join.
E2_WINNER = "common_grid"
# Event network: "zonenet" (E1's CNN) or "mnv3" (MobileNetV3-Small; then E2_WINNER is mnv3_place or
#            mnv3_msad and E1_WINNER a MobileNetV3 input such as mnv3s_count_40_norm).
EVENT_NET = "zonenet"
# Set to True once the three lines above hold the real winners.
WINNERS_CONFIRMED = False
# =================================================================================

E2_APPROACHES = {   # name -> event net it needs; single-join ones list (event branch, view, channels)
    "shrink_input": "zonenet", "learned_down": "zonenet", "resizer": "zonenet", "common_grid": "zonenet",
    "msad": "zonenet", "inflate_thermal": "zonenet", "mnv3_place": "mnv3", "mnv3_msad": "mnv3"}
MID_OPS = ("concat", "add", "scalar_gate", "channel_gate", "attention")
cbr = E2.cbr


# ---------------------------------------------------------------- mid-fusion operators
# Each takes thermal features t (b, ct, h, w), event features e already on t's grid (b, ce, h, w) and the
# coverage channel cov (b, 1, h, w), and returns a map with .out_ch channels on the same grid.
# Shared adaptation: in the papers both branches have the same channel count at each join; ours do not
# (and we have the coverage channel), so the event side first goes through P = 1 x 1 conv + BN from
# (ce + 1) to ct channels. "concat" needs no P and is E2's join exactly.

class Concat(nn.Module):
    def __init__(self, ct, ce):
        super().__init__()
        self.out_ch = ct + ce + 1

    def forward(self, t, e, cov):
        return torch.cat([t, e, cov], 1)


class Add(nn.Module):
    """Plain sum t + P(e, cov) (Melcarne's "Add" ablation, f_T + f_E)."""

    def __init__(self, ct, ce):
        super().__init__()
        self.out_ch = ct
        self.proj = nn.Sequential(nn.Conv2d(ce + 1, ct, 1, bias=False), nn.BatchNorm2d(ct))

    def event_term(self, e, cov):
        return self.proj(torch.cat([e, cov], 1))

    def forward(self, t, e, cov):
        return t + self.event_term(e, cov)


class ScalarGate(Add):
    """Melcarne & Dugelay, eq. 3: f_TE = f_T + a_i * f_E, a_i one learned scalar per fusion level i (a
    parameter, not computed from the input), applied at every level, which we follow at every join E2's
    winner has. Thermal is always kept; the gate decides how much event signal to inject.
    Ours: f_E = P(e, cov) (channel mismatch, above). The paper does not give a_i's start value; we start
    at 0 (thermal only, events let in as they help). No constraint on a_i, as in the paper."""

    def __init__(self, ct, ce):
        super().__init__(ct, ce)
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, t, e, cov):
        return t + self.alpha * self.event_term(e, cov)


class SEGate(nn.Module):
    """x * sigmoid(conv1x1(avgpool(x))): squeeze-and-excitation without a reduction, one gate per channel."""

    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 1)

    def forward(self, x):
        return x * torch.sigmoid(self.conv(x.mean((2, 3), keepdim=True)))


class ChannelGate(Add):
    """Li et al., Channel Selection Fusion (CSF), eq. 8: each branch is re-weighted per channel by its own
    gate, s = x * gate(x), and the two are summed: F = s_ANN + s_SNN. Here F = gate_T(t) + gate_E(P(e, cov)).
    Eq. 8 is printed as AvgPool(Conv(Sigmoid(x))), but Fig. 2 draws AvgPool -> Conv -> Sigmoid and the text
    says it is inspired by squeeze-and-excitation (Hu et al. 2018), so we use that order:
    sigmoid(conv(avgpool(x))). Separate gates per branch ("the same operation flow" for each). The paper's
    SNN-side sum over time steps does not apply (our event branch is a CNN)."""

    def __init__(self, ct, ce):
        super().__init__(ct, ce)
        self.gate_t, self.gate_e = SEGate(ct), SEGate(ct)

    def forward(self, t, e, cov):
        return self.gate_t(t) + self.gate_e(self.event_term(e, cov))


def mean_std(x, eps=1e-5):
    """Per-sample, per-channel mean and std over the spatial cells (CAFR eq. 10)."""
    m = x.mean((2, 3), keepdim=True)
    return m, (x.var((2, 3), keepdim=True, unbiased=False) + eps).sqrt()


class CrossSelfAttention(nn.Module):
    """One direction of CAFR (eqs. 6-9): attention map from the *other* sensor's query and key, applied to
    this sensor's value, F_ca = softmax(Q_o K_o^T / sqrt(d)) V_s, over all spatial cells; then a 1 x 1
    projection W (eq. 9) and feature refinement (AdaIN): F' = std(F_enh) (F_w - mean(F_w)) / std(F_w)
    + mean(F_enh), no learned affine. Q/K/V at ct/8 channels as in the authors' code (Attention.py)."""

    def __init__(self, c):
        super().__init__()
        self.d = max(c // 8, 1)
        self.q, self.k, self.v = (nn.Conv2d(c, self.d, 1) for _ in range(3))
        self.w = nn.Conv2d(self.d, c, 1)

    def forward(self, own, other):
        b, c, h, w = own.shape
        q = self.q(other).flatten(2).transpose(1, 2)                       # (b, hw, d)
        k = self.k(other).flatten(2)                                       # (b, d, hw)
        v = self.v(own).flatten(2).transpose(1, 2)                         # (b, hw, d)
        a = torch.softmax(q @ k / math.sqrt(self.d), -1)
        fw = self.w((a @ v).transpose(1, 2).reshape(b, self.d, h, w))
        m_w, s_w = mean_std(fw)
        m_e, s_e = mean_std(own)
        return s_e * (fw - m_w) / s_w + m_e


class Attention(nn.Module):
    """Cao et al., CAFR module (eqs. 4-9), between the two branches at each join:
      F_a = Conv1x1(F) per sensor                                   (eq. 4; for events this is P(e, cov))
      F_enh_t = F_a_t * F_a_e + F_a_t,  F_enh_e = F_a_t * F_a_e + F_a_e          (eq. 5, "Mul&Add")
      bidirectional cross-self-attention + feature refinement, one per direction  (eqs. 6-9)
      F_o = concat(F'_t, F'_e)  -> 2 ct channels                                 (eq. 9)
    Checked against the authors' code (github.com/HuCaoFighting/FRN). Where code and paper differ we follow
    the paper: the code has no 1/sqrt(d) and applies AdaIN the other way round (normalises F_enh with F_w's
    statistics). No positional encoding (none in paper or code). Ours: P replaces the event-side 1 x 1 conv
    (channel mismatch + coverage). The spatial attention products are added to MFLOPs (E1's cost() only
    hooks conv/linear layers): at 6 x 8 that is small, at MSAD's 24 x 32 join it is not."""

    def __init__(self, ct, ce):
        super().__init__()
        self.out_ch = 2 * ct
        self.act_t = nn.Conv2d(ct, ct, 1)
        self.proj = nn.Sequential(nn.Conv2d(ce + 1, ct, 1, bias=False), nn.BatchNorm2d(ct))
        self.to_t, self.to_e = CrossSelfAttention(ct), CrossSelfAttention(ct)
        self.attn_macs = 0

    def forward(self, t, e, cov):
        ta, ea = self.act_t(t), self.proj(torch.cat([e, cov], 1))
        mul = ta * ea
        te, ee = ta + mul, ea + mul
        n = t.shape[2] * t.shape[3]
        self.attn_macs = 2 * 2 * n * n * self.to_t.d                    # 2 directions x (q k^T, a v), per sample
        return torch.cat([self.to_t(te, ee), self.to_e(ee, te)], 1)


OPS = {"concat": Concat, "add": Add, "scalar_gate": ScalarGate, "channel_gate": ChannelGate,
       "attention": Attention}


class Fused(nn.Module):
    """Base: MFLOPs of attention products for E1's cost()."""

    @property
    def extra_macs(self):
        return sum(m.attn_macs for m in self.modules() if isinstance(m, Attention))


def placed(t, e, e_view):
    """Event features e onto t's grid, + coverage expanded to the batch (as E2's join())."""
    if e_view == "thermal":
        cov = E2.event_coverage(t.shape[2:], t)
    else:
        e, cov = place(e, e_view, "thermal", t.shape[2:])
    return e, cov.expand(t.shape[0], -1, -1, -1)


# ---------------------------------------------------------------- E2's models with a swappable operator

class SingleJoin(Fused):
    """E2's ConcatFusion with the join operator swapped: thermal stem, event branch placed on the thermal
    grid, op, conv(op.out_ch -> 64), zone head. With op = concat it is ConcatFusion layer for layer."""

    def __init__(self, event_branch, event_view, ev_ch, op):
        super().__init__()
        self.thermal, self.event, self.event_view = E2.thermal_stem(), event_branch, event_view
        self.op = OPS[op](TH_W[E2.JOIN_LAYERS - 1], ev_ch)
        self.fuse = cbr(self.op.out_ch, TH_W[E2.JOIN_LAYERS])
        self.after = cbr(TH_W[3], TH_W[4], TH_S[3]) if E2.JOIN_LAYERS == 3 else nn.Identity()
        self.head = nn.Linear(TH_W[4] * 6, N_Z * N_C)

    def forward(self, x):
        th, ev = x[0], x[1:] if len(x) > 2 else x[1]
        t = self.thermal(th)
        e, cov = placed(t, self.event(ev), self.event_view)
        return self.head(grid_pool(self.after(self.fuse(self.op(t, e, cov))), "thermal")).view(-1, N_Z, N_C)


class MSADJoin(Fused):
    """E2's MSADFusion (E1 CNN event stages) or MNV3MSAD (MobileNetV3 stages) with the operator swapped
    at all three joins (24 x 32, 12 x 16, 6 x 8)."""

    def __init__(self, ch, op, mnv3=False):
        super().__init__()
        w = TH_W
        if mnv3:
            f = E2.mnv3_features()
            self.ev = nn.ModuleList([f[:4], f[4:9], f[9:]])
            ec = (24, 48, 576)
        else:
            self.ev = nn.ModuleList([nn.Sequential(cbr(ch, EV_W[0], 2), cbr(EV_W[0], EV_W[0], 5, 5)),
                                     nn.Sequential(cbr(EV_W[0], EV_W[1], 2), cbr(EV_W[1], EV_W[3], 1)),
                                     cbr(EV_W[3], EV_W[3], 2)])
            ec = (EV_W[0], EV_W[3], EV_W[3])
        self.ops = nn.ModuleList([OPS[op](w[0], ec[0]), OPS[op](w[2], ec[1]), OPS[op](w[3], ec[2])])
        self.t1, self.t2 = cbr(1, w[0], 1), cbr(self.ops[0].out_ch, w[1], 2)
        self.t3, self.t4 = cbr(w[1], w[2], 1), cbr(self.ops[1].out_ch, w[3], 2)
        self.fuse = cbr(self.ops[2].out_ch, w[4])
        self.head = nn.Linear(w[4] * 6, N_Z * N_C)

    def forward(self, x):
        th, ev = x
        e1 = self.ev[0](ev); e2 = self.ev[1](e1); e3 = self.ev[2](e2)
        t = self.t1(th)
        t = self.t2(self.ops[0](t, *placed(t, e1, "event")))
        t = self.t3(t)
        t = self.t4(self.ops[1](t, *placed(t, e2, "event")))
        f = self.fuse(self.ops[2](t, *placed(t, e3, "event")))
        return self.head(grid_pool(f, "thermal")).view(-1, N_Z, N_C)


class InflateJoin(Fused):
    """E2's InflateThermal with the operator swapped: thermal enlarged onto the event grid, both through
    E1's event-CNN layers, op (thermal as the base), conv, zone head over the event view."""

    def __init__(self, ch, op):
        super().__init__()
        self.thermal, self.event = E2.stack(1, EV_W[:4], EV_S[:4]), E2.stack(ch, EV_W[:4], EV_S[:4])
        self.op = OPS[op](EV_W[3], EV_W[3])
        self.fuse = cbr(self.op.out_ch, EV_W[3])
        self.head = nn.Linear(EV_W[3] * 6, N_Z * N_C)

    def forward(self, x):
        th, ev = x
        big, cov = place(th, "thermal", "event", ev.shape[2:])
        fe = self.event(ev)
        c = area_pool(cov, fe.shape[2:]).expand(fe.shape[0], -1, -1, -1)
        return self.head(grid_pool(self.fuse(self.op(self.thermal(big), fe, c)), "event")).view(-1, N_Z, N_C)


# ---------------------------------------------------------------- early and late fusion

class Early(nn.Module):
    """Stack the inputs, one CNN. The grid follows E2's winner: thermal's 24 x 32 (events summed onto it,
    as e2_shrink_input; thermal CNN layers) unless E2's winner works at event resolution (inflate_thermal,
    MobileNetV3), then the event grid (thermal enlarged onto it; event CNN / MobileNetV3). Coverage is
    stacked as one more channel."""

    def __init__(self, ch, grid, mnv3=False):
        super().__init__()
        self.grid = grid
        if mnv3:
            self.net = E1.MobileNetZone()
            old = self.net.features[0][0]                    # ImageNet conv, 3 -> 16
            new = nn.Conv2d(old.in_channels + 2, old.out_channels, old.kernel_size, old.stride, old.padding,
                            bias=False)
            with torch.no_grad():                            # keep the pretrained filters; thermal and
                new.weight.zero_()                           # coverage start at 0 and are learned
                new.weight[:, :old.in_channels] = old.weight
            self.net.features[0][0] = new
        elif grid == "thermal":
            self.net = ZoneNet(1 + ch + 1, TH_W, TH_S, view="thermal")
        else:
            self.net = ZoneNet(ch + 2, EV_W, EV_S, view="event")

    def forward(self, x):
        th, ev = x
        if self.grid == "thermal":
            cov = E2.event_coverage(th.shape[2:], th).expand(th.shape[0], -1, -1, -1)
            return self.net(torch.cat([th, ev, cov], 1))
        big, cov = place(th, "thermal", "event", ev.shape[2:])
        return self.net(torch.cat([ev, big, cov.expand(th.shape[0], -1, -1, -1)], 1))


class LateBlend(nn.Module):
    """Mohsen & Safa (Thermal-Gyro), eq. 2: y_fus = K y_thermal + (1 - K) y_other, with the gain K in [0, 1]
    inferred per input from the thermal backbone's features (flatten -> FC 120 ReLU -> one sigmoid neuron),
    like a Kalman gain: the worse the thermal input, the more weight on the other sensor.
    Ours: classification, so the blend is of the two models' class probabilities (theirs blends two
    rotation-speed estimates); the "other" estimate is the event model, which is learned (their gyro
    average is not), and both models train end-to-end through the blend. The thermal features fed to K are
    the thermal CNN's zone-pooled map (what its head sees). One K per sample, as in the paper. Returns
    log p, so E1's cross-entropy trains it."""

    def __init__(self, event_net):
        super().__init__()
        self.thermal, self.event = ZoneNet(1, TH_W, TH_S, view="thermal"), event_net
        self.gain = nn.Sequential(nn.Linear(self.thermal.head.in_features, 120), nn.ReLU(inplace=True),
                                  nn.Linear(120, 1))

    def forward(self, x):
        th, ev = x
        f = grid_pool(self.thermal.features(th), "thermal")
        k = torch.sigmoid(self.gain(f)).view(-1, 1, 1)
        p_t = torch.softmax(self.thermal.head(f).view(-1, N_Z, N_C), -1)
        p = k * p_t + (1 - k) * torch.softmax(self.event(ev), -1)
        return torch.log(p.clamp_min(1e-8))


# ---------------------------------------------------------------- registering the models

def register(event_input, approach, event_net):
    """E2's register() adds its inputs and models (we borrow their input builders); then the E3 models."""
    if approach not in E2_APPROACHES:
        raise SystemExit(f"unknown E2 approach {approach}; choose from {list(E2_APPROACHES)}")
    if E2_APPROACHES[approach] != event_net:
        raise SystemExit(f"E2 approach {approach} needs --event-net {E2_APPROACHES[approach]}")
    E2.register(event_input, event_net)
    base = SPECS[event_input]
    keys = E1.E1_KEYS.get(event_input, [])
    mnv3 = event_net == "mnv3"
    ch = None if mnv3 else base["net"]().features[0][0].in_channels
    winner = SPECS[f"e2_{approach}"]                      # its build/prep feed every mid model
    both = SPECS["e2_zone_concat"]                        # (thermal, native events)

    if approach == "msad" or approach == "mnv3_msad":
        mid = lambda op: (lambda: MSADJoin(ch, op, mnv3))
    elif approach == "inflate_thermal":
        mid = lambda op: (lambda: InflateJoin(ch, op))
    else:
        branch = {"shrink_input": lambda: (E2.shrink_branch(ch), "thermal", EV_W[E2.JOIN_LAYERS - 1]),
                  "learned_down": lambda: (E2.learned_down_branch(ch), "event", EV_W[E2.JOIN_LAYERS - 1]),
                  "resizer": lambda: (nn.Sequential(E2.Resizer(ch), E2.shrink_branch(ch)), "thermal",
                                      EV_W[E2.JOIN_LAYERS - 1]),
                  "common_grid": lambda: (E2.common_grid_branch(ch), "event", EV_W[E2.JOIN_LAYERS - 1]),
                  "mnv3_place": lambda: (E2.MNV3Place(), "event", 576)}[approach]
        mid = lambda op: (lambda: SingleJoin(*branch(), op))

    names = []
    for op in MID_OPS:
        E1.spec(f"e3_mid_{op}", "E3", mid(op), winner["build"], winner["prep"], winner["shape"], winner["source"])
        names.append(f"e3_mid_{op}")
    grid = "event" if (mnv3 or approach == "inflate_thermal") else "thermal"
    early_src = both if grid == "event" else SPECS["e2_shrink_input"]
    E1.spec("e3_early", "E3", lambda: Early(ch, grid, mnv3), early_src["build"], early_src["prep"],
            f"stacked on the {grid} grid", early_src["source"])
    E1.spec("e3_late_blend", "E3", lambda: LateBlend(base["net"]()), both["build"], both["prep"],
            both["shape"], both["source"])
    for n in names + ["e3_early", "e3_late_blend"]:
        E1.E1_KEYS[n] = keys
    return ["thermal", "thermal_matched", event_input, "e3_early"] + names + ["e3_late_blend"]


# ---------------------------------------------------------------- report

def pareto(points):
    """Names on the F1-vs-MFLOPs front: no other model is at least as good on both and better on one."""
    front = []
    for m, (f, c) in points.items():
        if not any((f2 >= f and c2 <= c) and (f2 > f or c2 < c) for m2, (f2, c2) in points.items() if m2 != m):
            front.append(m)
    return front


def report(out, recs, models, ev_name, t, P, rows_all, groups, costs, args, seeds_done, device, split_note):
    draws = E1.block_draws(groups, np.array([i for _, i in rows_all]), np.random.default_rng(0))
    preds = {m: [p.argmax(-1) for p in P[m]] for m in models}
    preds["majority"] = [P["__majority"]] * seeds_done
    cost_of = dict(costs)
    if "thermal" in P and ev_name in P:
        preds["late average"] = [((a + b) / 2).argmax(-1) for a, b in zip(P["thermal"], P[ev_name])]
        preds["oracle"] = [np.where(a.argmax(-1) == t, a.argmax(-1), b.argmax(-1))
                           for a, b in zip(P["thermal"], P[ev_name])]
        if "thermal" in costs and ev_name in costs:
            cost_of["late average"] = tuple(a + b for a, b in zip(costs["thermal"], costs[ev_name]))
    order = ["majority", "thermal", "thermal_matched", ev_name, "oracle", "e3_early", "e3_mid_concat",
             "e3_mid_add", "e3_mid_scalar_gate", "e3_mid_channel_gate", "e3_mid_attention", "late average",
             "e3_late_blend"]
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

    fusions = [m for m in order if m.startswith("e3_") or m == "late average"]
    front = pareto({m: (res[m]["macro_f1"][0], cost_of[m][1]) for m in fusions + ["thermal"] if m in cost_of})
    fmt = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    pct = lambda v: f"{100 * v[0]:.1f}% [{100 * v[1]:.1f}, {100 * v[2]:.1f}]"
    stamp = [] if WINNERS_CONFIRMED else [
        "> **PLACEHOLDER WINNERS**: the E1 input and E2 approach below are stand-ins, not the confirmed "
        "winners. Set them in e3_fusion.py (PLUG IN THE WINNERS) and WINNERS_CONFIRMED = True.", ""]
    rec_list = ", ".join(f"{r['name']} ({len(r['y'])})" for r in recs)
    md = ["# E3: the fusion method", ""] + stamp + [
        f"Fixed: event input `{ev_name}` (E1 winner), E2 approach `{args.e2_approach}` "
        f"(event net {args.event_net}, join at {args.join}). Only the fusion operator changes; "
        "`e3_mid_concat` is the E2 winner itself.",
        f"Recordings: {rec_list}; {len(t)} test samples × 3 zones. Split: {split_note}. "
        f"Seeds finished: {seeds_done} of {args.seeds}; {args.epochs} epochs; device {device}. "
        f"Registration: {args.register}; flips: {'on' if E1.FLIP else 'off'}.",
        f"Brackets: 95% CI from resampling 10 s blocks within each test recording ({E1.BOOT} draws). "
        "Δ = paired difference in macro F1: ✓ = CI above 0, ✗ = CI below 0. "
        "★ = on the F1-vs-MFLOPs front among thermal and the fusions (nothing else is both better and cheaper).",
        "", "| Model | Kind | Macro F1 (main) | Δ vs thermal | Δ vs thermal_matched | Δ vs mid concat (E2) | "
        "Zones correct | Missed obstacles | Params | MFLOPs | CPU ms |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    kind = lambda m: ("early" if m == "e3_early" else "mid" if m.startswith("e3_mid") else
                      "late" if m in ("late average", "e3_late_blend") else "reference")
    for m in order:
        p, fl, ms = cost_of.get(m, (0, 0, 0))
        cst = f"{p:,} | {fl:.1f} | {ms:.2f}" if m in cost_of else "— | — | —"
        md.append(f"| {m}{' ★' if m in front else ''} | {kind(m)} | {fmt(res[m]['macro_f1'])} | "
                  f"{delta(m, 'thermal')} | {delta(m, 'thermal_matched')} | {delta(m, 'e3_mid_concat')} | "
                  f"{pct(res[m]['zones_correct'])} | {pct(res[m]['missed'])} | {cst} |")
    md += ["", "Oracle = per zone, right if either the thermal or the event model is right (not a reachable "
           "ceiling: see e2_diagnose.py). Late average costs both models. MFLOPs = 2 × multiply-adds "
           "(+ attention products); CPU ms = batch 1, one thread, not counting building the input.", ""]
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
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "kind", "macro_f1", "f1_lo", "f1_hi", "zones_correct", "zc_lo", "zc_hi", "missed",
                    "missed_lo", "missed_hi", "params", "mflops", "cpu_ms", "pareto"])
        for m in order:
            w.writerow([m, kind(m)] + [f"{v:.4f}" for k in ("macro_f1", "zones_correct", "missed") for v in res[m][k]]
                       + list(cost_of.get(m, ("", "", ""))) + [int(m in front)])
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
    ap.add_argument("--e1-cache", default="", help="needed unless the event input comes from the 40 ms cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--event-input", default=E1_WINNER, help=f"E1 winner (default: {E1_WINNER})")
    ap.add_argument("--e2-approach", default=E2_WINNER, choices=list(E2_APPROACHES),
                    help=f"E2 winner without 'e2_' (default: {E2_WINNER})")
    ap.add_argument("--event-net", choices=("zonenet", "mnv3"), default=EVENT_NET)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--split", choices=("recording", "blocks", "place"), default="recording")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--models", default="all", help="comma-separated subset, or 'all'")
    ap.add_argument("--recordings", default="")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="1 seed, 1 epoch, 24 samples per recording")
    ap.add_argument("--join", choices=("6x8", "12x16"), default="6x8", help="as E2 (single-join approaches)")
    ap.add_argument("--only-seed", type=int, default=-1)
    ap.add_argument("--flip", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--register", default="m2dgr")
    args = ap.parse_args()
    if args.smoke:
        args.seeds, args.epochs, args.max_samples = 1, 1, args.max_samples or 24
    E2.JOIN_LAYERS = 3 if args.join == "12x16" else 4
    all_models = register(args.event_input, args.e2_approach, args.event_net)
    models = all_models if args.models == "all" else [m for m in all_models if m in args.models.split(",")]
    if SPECS[args.event_input]["source"] == "bag" and not args.e1_cache:
        raise SystemExit(f"{args.event_input} is built from the bags: pass --e1-cache")
    if not WINNERS_CONFIRMED:
        print("WARNING: PLACEHOLDER WINNERS (set them in e3_fusion.py, PLUG IN THE WINNERS)", flush=True)
    out = Path(args.out).expanduser()
    (out / "runs").mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    recs = E1.load(args)
    width = recs[0]["events"].shape[-1]
    fold_list = list(folds(recs, args.split))
    split_note = ("hold out one place type at a time (" + ", ".join(n for n, _, _ in fold_list) + ")"
                  if args.split == "place" else
                  "leave one recording out" if args.split == "recording" and len(recs) > 1 else
                  "5 held-out time blocks per recording, 1 s gap (seen places)")
    print(f"{len(recs)} recordings; {len(fold_list)} folds; models {models}; device {device}", flush=True)
    (out / "config.json").write_text(json.dumps(vars(args) | {"models": models, "device": device,
                                                              "winners_confirmed": WINNERS_CONFIRMED}, indent=1))
    t = np.concatenate([np.stack([recs[r]["y"][i] for r, i in te]) for _, _, te in fold_list])
    groups = np.array([name for name, _, te in fold_list for _ in te])
    rows_all = [(recs[r]["name"], i) for _, _, te in fold_list for r, i in te]
    major = []
    for _, tr, te in fold_list:
        ytr = np.stack([recs[r]["y"][i] for r, i in tr])
        major.append(np.tile([np.bincount(ytr[:, z], minlength=N_C).argmax() for z in range(N_Z)], (len(te), 1)))
    E1.need_e1(recs, models, args.e1_cache)
    costs, P = {}, {m: [] for m in models}
    seeds = [args.only_seed] if args.only_seed >= 0 else range(args.seeds)
    for seed in seeds:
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
                    print(f"seed {seed} {m:>20s} test {name}: {time.time() - t0:.0f} s", flush=True)
                parts.append(prob)
            P[m].append(np.concatenate(parts))
        P["__majority"] = np.concatenate(major)
        if args.only_seed < 0:
            report(out, recs, models, args.event_input, t, P, rows_all, groups, costs, args, seed + 1, device,
                   split_note)
        del P["__majority"]
    if args.smoke:
        print("\nSMOKE TEST PASSED: every E3 model trained, predicted and was reported.")


if __name__ == "__main__":
    main()
