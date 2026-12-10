# E1: event representation

Recordings: door_01 (1191), door_02 (299), hall_01 (1407), hall_02 (514), hall_03 (658), hall_04 (726), hall_05 (1609), lift_01 (900), lift_02 (1952), lift_03 (1010), lift_04 (1196), room_01 (290), room_02 (300), room_03 (511); 12563 test samples × 3 zones. Task: clear / person / furniture / other per zone. Split: hold out one place type at a time (door, hall, lift, room). Seeds finished: 3 of 3; 30 epochs; device cuda.
Brackets: 95% CI from resampling 10 s blocks within each test recording (1000 draws). Δ F1 is paired against `count_40` (the input used so far): ✓ = CI above 0 (better), ✗ = below 0.

## E1 comparison (events only, our settings: every input sees the same 240 ms)

| Input | Source | Network input | Macro F1 (main) | Δ F1 vs count_40 | Zones correct | Missed obstacles | Params | MFLOPs | CPU ms |
|---|---|---|---|---|---|---|---|---|---|
| count_40 | 40 ms cache | 2 × 240 × 320 | 0.297 [0.284, 0.309] |  | 44.6% [43.1, 45.9] | 41.8% [39.1, 44.1] | 102,156 | 143.8 | 1.69 |
| count_40_norm | 40 ms cache | 2 × 240 × 320 | 0.329 [0.314, 0.342] | +0.032 [+0.024, +0.039] ✓ | 47.5% [46.0, 49.1] | 40.8% [38.2, 43.2] | 102,156 | 143.8 | 1.66 |
| count_240_norm | 40 ms cache | 2 × 240 × 320 | 0.319 [0.304, 0.333] | +0.022 [+0.013, +0.032] ✓ | 47.7% [46.0, 49.6] | 41.5% [38.6, 44.4] | 102,156 | 143.8 | 1.69 |
| fixed_n_50k | bag | 2 × 240 × 320 | 0.317 [0.303, 0.329] | +0.019 [+0.009, +0.028] ✓ | 49.4% [47.8, 51.1] | 46.9% [44.5, 49.4] | 102,156 | 143.8 | 1.69 |
| fixed_n_200k | bag | 2 × 240 × 320 | 0.321 [0.306, 0.334] | +0.024 [+0.015, +0.033] ✓ | 49.0% [47.3, 50.7] | 46.7% [43.8, 49.4] | 102,156 | 143.8 | 1.67 |
| fixed_n_800k | bag | 2 × 240 × 320 | 0.321 [0.304, 0.335] | +0.023 [+0.013, +0.034] ✓ | 48.5% [46.6, 50.3] | 44.1% [41.1, 47.1] | 102,156 | 143.8 | 1.69 |
| voxel_6 | bag | 6 × 240 × 320 | 0.312 [0.296, 0.326] | +0.015 [+0.007, +0.022] ✓ | 45.2% [43.5, 46.9] | 37.1% [34.2, 39.9] | 102,732 | 165.9 | 1.80 |

## E1 with each paper's own settings

| Input | Source | Network input | Macro F1 (main) | Δ F1 vs count_40 | Zones correct | Missed obstacles | Params | MFLOPs | CPU ms |
|---|---|---|---|---|---|---|---|---|---|
| voxel5_norm | bag | 5 × 240 × 320 | 0.313 [0.298, 0.328] | +0.016 [+0.009, +0.024] ✓ | 45.7% [44.2, 47.5] | 40.4% [37.6, 43.2] | 102,588 | 160.4 | 1.77 |
| snn_voxel5 | bag | 5 steps × 1 × 240 × 320 | 0.304 [0.287, 0.318] | +0.007 [-0.002, +0.016] | 43.3% [41.4, 45.1] | 36.3% [33.4, 39.1] | 102,012 | 691.2 | 20.23 |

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
| count_240_norm | 0.656 | 0.155 | 0.240 | 0.237 |
| fixed_n_50k | 0.669 | 0.194 | 0.173 | 0.237 |
| fixed_n_200k | 0.662 | 0.164 | 0.221 | 0.245 |
| fixed_n_800k | 0.659 | 0.170 | 0.221 | 0.244 |
| voxel5_norm | 0.628 | 0.171 | 0.224 | 0.250 |
| voxel_6 | 0.625 | 0.197 | 0.215 | 0.236 |
| snn_voxel5 | 0.603 | 0.208 | 0.204 | 0.226 |

## Macro F1 per test recording (place)

| Input | door_01 | door_02 | hall_01 | hall_02 | hall_03 | hall_04 | hall_05 | lift_01 | lift_02 | lift_03 | lift_04 | room_01 | room_02 | room_03 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| majority | 0.194 | 0.243 | 0.201 | 0.199 | 0.226 | 0.197 | 0.220 | 0.183 | 0.203 | 0.197 | 0.199 | 0.114 | 0.155 | 0.156 |
| count_40 | 0.309 | 0.250 | 0.316 | 0.283 | 0.263 | 0.322 | 0.282 | 0.301 | 0.230 | 0.251 | 0.278 | 0.216 | 0.217 | 0.210 |
| count_40_norm | 0.332 | 0.235 | 0.335 | 0.284 | 0.261 | 0.348 | 0.345 | 0.314 | 0.255 | 0.300 | 0.296 | 0.225 | 0.245 | 0.239 |
| count_240_norm | 0.347 | 0.227 | 0.345 | 0.265 | 0.267 | 0.376 | 0.379 | 0.304 | 0.252 | 0.311 | 0.299 | 0.168 | 0.206 | 0.194 |
| fixed_n_50k | 0.358 | 0.257 | 0.302 | 0.285 | 0.267 | 0.340 | 0.323 | 0.269 | 0.269 | 0.307 | 0.296 | 0.204 | 0.211 | 0.230 |
| fixed_n_200k | 0.351 | 0.259 | 0.332 | 0.283 | 0.281 | 0.377 | 0.338 | 0.310 | 0.244 | 0.297 | 0.320 | 0.167 | 0.191 | 0.209 |
| fixed_n_800k | 0.326 | 0.227 | 0.358 | 0.267 | 0.273 | 0.377 | 0.353 | 0.276 | 0.233 | 0.295 | 0.315 | 0.199 | 0.242 | 0.238 |
| voxel5_norm | 0.345 | 0.231 | 0.349 | 0.267 | 0.273 | 0.376 | 0.325 | 0.327 | 0.230 | 0.248 | 0.279 | 0.189 | 0.205 | 0.233 |
| voxel_6 | 0.298 | 0.227 | 0.321 | 0.276 | 0.245 | 0.376 | 0.327 | 0.296 | 0.226 | 0.275 | 0.288 | 0.226 | 0.238 | 0.259 |
| snn_voxel5 | 0.330 | 0.213 | 0.299 | 0.251 | 0.261 | 0.341 | 0.308 | 0.325 | 0.244 | 0.219 | 0.287 | 0.195 | 0.210 | 0.229 |

Spiking networks, mean share of neurons spiking per step on test data: snn_voxel5 8.1%.

## Fixed number of events: how long the windows were

Median window length in ms (in brackets: share of samples where the 1 s cap was hit first).

| Recording | 26,880 events | 50,000 events | 200,000 events | 800,000 events |
|---|---|---|---|---|
| door_01 | 39 (0%) | 73 (0%) | 269 (20%) | 955 (48%) |
| door_02 | 14 (0%) | 27 (0%) | 110 (6%) | 434 (17%) |
| hall_01 | 19 (0%) | 35 (0%) | 135 (3%) | 542 (28%) |
| hall_02 | 8 (0%) | 14 (0%) | 53 (3%) | 206 (7%) |
| hall_03 | 7 (0%) | 12 (0%) | 48 (1%) | 186 (3%) |
| hall_04 | 13 (0%) | 24 (0%) | 97 (1%) | 387 (15%) |
| hall_05 | 21 (0%) | 39 (0%) | 153 (3%) | 595 (25%) |
| lift_01 | 47 (0%) | 84 (0%) | 334 (31%) | 1000 (57%) |
| lift_02 | 58 (0%) | 106 (0%) | 422 (34%) | 1000 (57%) |
| lift_03 | 34 (0%) | 62 (0%) | 257 (29%) | 969 (49%) |
| lift_04 | 22 (0%) | 41 (0%) | 156 (22%) | 600 (42%) |
| room_01 | 5 (0%) | 7 (0%) | 19 (0%) | 87 (0%) |
| room_02 | 7 (0%) | 9 (0%) | 15 (0%) | 78 (0%) |
| room_03 | 5 (0%) | 7 (0%) | 14 (0%) | 73 (0%) |

Test labels (all zones): clear 25025 (66%), person 4234 (11%), furniture 2143 (6%), other 6287 (17%)
