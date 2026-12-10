# Rawan's E1 runs on DeepNet (before registration)

All runs here used the code at commit `b9025d6` (no sensor registration, old `grid_pool` with
`tensor_split` zones, left/right flips on), held-out place type split, 14 M2DGR recordings,
12,563 test samples x 3 zones. They are **not** comparable 1:1 with `results_registered/`.

| Folder | What | Seeds |
|---|---|---|
| `e1_all/` | full E1, all 26 models (eventmg_style skipped: mamba-ssm did not install) | 1 |
| `e1_seeds3/` | top inputs + new `count_40_norm` / `count_240_norm` | 3 |
| `e1_mnv3/` | `count_40`, `count_40_norm`, new `mnv3s_count_40_norm` | 3 |

Raw data (cache/, e1/) stays on DeepNet (`/data1/relghali/e1_run`), too large for git.
`predictions.csv` files are left out (7 MB each); they are on DeepNet in the same results folders.

## Code changes (this branch, `e1_representations.py`, lines marked `[added]`)
1. **`count_40_norm`, `count_240_norm`**: the count image rescaled so every sample holds 50,000 events
   (`count_norm`), then the usual log scale. Tests whether evening out event density is why
   `fixed_n_*` beats `count_40`. Decided before seeing results.
2. **`mnv3s_count_40_norm`**: torchvision MobileNetV3-Small with ImageNet weights on the
   `count_40_norm` input. Minimal changes: a third input channel (darker + brighter) so the pretrained
   first layer is kept, and the ImageNet classifier replaced by the E1 zone head (6 zone cells via
   `grid_pool(x, view)`, then one linear layer). Tests whether ZoneNet (~63x63 px receptive field on a
   240x320 image) is what holds events back.
   Ported onto your latest `grid_pool(x, view)`; checked locally (forward + backward, CPU).
3. The Python 3.10 f-string fix I also made is already in your commit `4f64099`, so it is not repeated.

## Results
**3 seeds** (`e1_seeds3`, `e1_mnv3`; macro F1 [95% CI], Δ paired vs count_40):

| Input | F1 | Δ vs count_40 | Zones correct | Missed obstacles | CPU ms |
|---|---|---|---|---|---|
| mnv3s_count_40_norm | 0.362 [0.345, 0.377] | +0.065 ✓ | 62.8% | **67.2%** | 4.8 |
| count_40_norm | 0.329 [0.314, 0.342] | +0.032 ✓ | 47.5% | 40.8% | 1.7 |
| fixed_n_200k | 0.321 [0.306, 0.334] | +0.024 ✓ | 49.0% | 46.7% | 1.7 |
| fixed_n_800k | 0.321 [0.304, 0.335] | +0.023 ✓ | 48.5% | 44.1% | 1.7 |
| count_240_norm | 0.319 [0.304, 0.333] | +0.022 ✓ | 47.7% | 41.5% | 1.7 |
| fixed_n_50k | 0.317 [0.303, 0.329] | +0.019 ✓ | 49.4% | 46.9% | 1.7 |
| voxel5_norm | 0.313 [0.298, 0.328] | +0.016 ✓ | 45.7% | 40.4% | 1.8 |
| voxel_6 | 0.312 [0.296, 0.326] | +0.015 ✓ | 45.2% | 37.1% | 1.8 |
| snn_voxel5 | 0.304 [0.287, 0.318] | +0.007 (n.s.; was ✓ with 1 seed) | 43.3% | 36.3% | 20.2 |
| count_40 | 0.297 [0.284, 0.309] | — | 44.6% | 41.8% | 1.7 |

- **Density normalisation is what matters:** `count_40_norm` matches or beats `fixed_n_*`, from the
  40 ms cache (no bag needed), same cost.
- **MobileNetV3-Small has the highest F1 but misses far more obstacles** (67% vs 41%): it calls
  zones "clear" much more often (clear F1 0.78 vs 0.64; person F1 0.17 vs 0.23). Better on the headline
  metric, worse on the safety-relevant one. Worth rerunning with registration before concluding.
- Event-specific architectures (SNNs, graph, AEGNN) did not beat a CNN on event images (`e1_all`).

## Oracle check (`oracle_check.py`, on `e1_all/predictions.csv`)
The "oracle 75% vs thermal 63%" argument for fusion does not hold up: thermal OR count_40 = 74.7%,
but thermal OR *shuffled* count_40 predictions = 74.5%, thermal OR always-"clear" = 78.9%,
thermal OR thermal_x2 = 73.1%. Any second guess gives that gain, so it is not evidence that events
add information thermal lacks.

## Scripts
- `make_e1_chart.py`: F1 + CPU-time ranking chart from a results folder's `metrics.csv` and the ✓/✗
  in `summary.md` (copy it into the folder and run it; stdlib only).
- `oracle_check.py`: the controls above; run next to a `predictions.csv`.
