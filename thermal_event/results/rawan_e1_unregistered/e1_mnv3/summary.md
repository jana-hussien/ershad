# E1: event representation

Recordings: door_01 (1191), door_02 (299), hall_01 (1407), hall_02 (514), hall_03 (658), hall_04 (726), hall_05 (1609), lift_01 (900), lift_02 (1952), lift_03 (1010), lift_04 (1196), room_01 (290), room_02 (300), room_03 (511); 12563 test samples × 3 zones. Task: clear / person / furniture / other per zone. Split: hold out one place type at a time (door, hall, lift, room). Seeds finished: 3 of 3; 30 epochs; device cuda.
Brackets: 95% CI from resampling 10 s blocks within each test recording (1000 draws). Δ F1 is paired against `count_40` (the input used so far): ✓ = CI above 0 (better), ✗ = below 0.

## E1 comparison (events only, our settings: every input sees the same 240 ms)

| Input | Source | Network input | Macro F1 (main) | Δ F1 vs count_40 | Zones correct | Missed obstacles | Params | MFLOPs | CPU ms |
|---|---|---|---|---|---|---|---|---|---|
| count_40 | 40 ms cache | 2 × 240 × 320 | 0.297 [0.284, 0.309] |  | 44.6% [43.1, 45.9] | 41.8% [39.1, 44.1] | 102,156 | 143.8 | 1.71 |
| count_40_norm | 40 ms cache | 2 × 240 × 320 | 0.329 [0.314, 0.342] | +0.032 [+0.024, +0.039] ✓ | 47.5% [46.0, 49.1] | 40.8% [38.2, 43.2] | 102,156 | 143.8 | 1.67 |
| mnv3s_count_40_norm | 40 ms cache | 3 × 240 × 320 (MobileNetV3-Small, ImageNet) | 0.362 [0.345, 0.377] | +0.065 [+0.051, +0.077] ✓ | 62.8% [60.8, 64.7] | 67.2% [64.5, 69.9] | 968,492 | 171.0 | 4.82 |

## References

| Input | Source | Network input | Macro F1 (main) | Δ F1 vs count_40 | Zones correct | Missed obstacles | Params | MFLOPs | CPU ms |
|---|---|---|---|---|---|---|---|---|---|
| majority | — | — | 0.199 [0.195, 0.204] | -0.098 [-0.112, -0.082] ✗ | 66.4% [64.0, 68.9] | 100.0% [100.0, 100.0] | 0 | 0.0 | 0.00 |

Missed obstacles = share of zones that hold a person / furniture / other object but were called clear.
MFLOPs for the spiking network are dense-equivalent (every step computed as a normal conv); CPU ms is one forward pass at batch 1 on one thread, excluding building the input from events.

## F1 per class

| Input | clear | person | furniture | other |
|---|---|---|---|---|
| majority | 0.798 | 0.000 | 0.000 | 0.000 |
| count_40 | 0.619 | 0.186 | 0.172 | 0.229 |
| count_40_norm | 0.644 | 0.230 | 0.215 | 0.236 |
| mnv3s_count_40_norm | 0.779 | 0.174 | 0.270 | 0.232 |

## Macro F1 per test recording (place)

| Input | door_01 | door_02 | hall_01 | hall_02 | hall_03 | hall_04 | hall_05 | lift_01 | lift_02 | lift_03 | lift_04 | room_01 | room_02 | room_03 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| majority | 0.194 | 0.243 | 0.201 | 0.199 | 0.226 | 0.197 | 0.220 | 0.183 | 0.203 | 0.197 | 0.199 | 0.114 | 0.155 | 0.156 |
| count_40 | 0.309 | 0.250 | 0.316 | 0.283 | 0.263 | 0.322 | 0.282 | 0.301 | 0.230 | 0.251 | 0.278 | 0.216 | 0.217 | 0.210 |
| count_40_norm | 0.332 | 0.235 | 0.335 | 0.284 | 0.261 | 0.348 | 0.345 | 0.314 | 0.255 | 0.300 | 0.296 | 0.225 | 0.245 | 0.239 |
| mnv3s_count_40_norm | 0.376 | 0.293 | 0.386 | 0.276 | 0.284 | 0.430 | 0.444 | 0.328 | 0.276 | 0.418 | 0.371 | 0.137 | 0.173 | 0.191 |

Test labels (all zones): clear 25025 (66%), person 4234 (11%), furniture 2143 (6%), other 6287 (17%)
