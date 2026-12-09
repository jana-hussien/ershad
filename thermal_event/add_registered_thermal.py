"""Add thermal rendered in another camera's view to a cache, from its bag (reads only the thermal topic).

Only needed for --register m2dgr_rgbview (the context ablation): the caches hold thermal over its whole
90 deg view; cut to the RGB (label) view that leaves about 20 x 15 real pixels. This renders the reference view from the raw
640 x 512 frames instead (simulate.thermal_to_mlx_registered) and stores it in samples.npz as
"thermal_reg" (+ "thermal_reg_rig"), which dataset.load_recording then uses. Nothing else changes.

    python add_registered_thermal.py BAG --cache cache/room_01 [--rig m2dgr]
"""
import argparse
from pathlib import Path

import numpy as np

import bag_io
import registration
import simulate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--dataset", choices=sorted(bag_io.DATASETS), default="m2dgr")
    ap.add_argument("--rig", default="m2dgr_rgbview")
    args = ap.parse_args()
    cache = Path(args.cache)
    s = dict(np.load(cache / "samples.npz"))
    reg = registration.Registration(args.rig)
    if "thermal_reg" in s and str(s["thermal_reg_rig"]) == reg.key:
        print(f"{cache} already has registered thermal for {reg.key}")
        return
    maps = reg.thermal_maps()
    thermal_t, _ = bag_io.read_images(args.bag, bag_io.DATASETS[args.dataset]["thermal"], keep=set())
    frame = {int(f): i for i, f in enumerate(np.searchsorted(thermal_t, s["t"]))}
    if not np.allclose(thermal_t[list(frame)], s["t"]):
        raise SystemExit("sample times do not match the bag's thermal frames: is this the right bag?")
    out = np.zeros_like(s["thermal"])
    done = np.zeros(len(out), bool)
    for f, _, img in bag_io.iter_images(args.bag, bag_io.DATASETS[args.dataset]["thermal"], keep=set(frame)):
        if img is not None:
            out[frame[f]] = simulate.thermal_to_mlx_registered(img, maps)
            done[frame[f]] = True
    if not done.all():
        raise SystemExit(f"{int((~done).sum())} thermal frames could not be read")
    s.update(thermal_reg=out, thermal_reg_rig=np.array(reg.key))
    tmp = cache / "samples.tmp.npz"
    np.savez_compressed(tmp, **s)
    tmp.replace(cache / "samples.npz")
    print(f"{cache}: added registered thermal ({reg.key}) for {len(out)} samples")


if __name__ == "__main__":
    main()
