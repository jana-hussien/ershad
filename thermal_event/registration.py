"""Put thermal, events and labels on one shared image grid (rough registration, no per-frame fitting).

Why: the model compares thermal and event features at the same grid position, and the zone labels
(left / centre / right) assume every sensor's "left third" is the same patch of the world. On M2DGR
the three cameras are side by side with different fields of view, so without this they are not:

    M2DGR rig (calib/calibration_results.txt; event FOV from the paper, Table II)
    camera   position (x, m)   view (H x V)    note
    thermal  -0.171 (left)     90.2 x 70.6     PLUG 617, strong barrel distortion (k1 = -0.44)
    RGB      -0.001 (centre)   55.9 x 44.8     RealSense colour, from its intrinsics (the spec's 69 deg is 16:9)
    event    +0.171 (right)    65.2 x 51.3     DVXplorer; no intrinsics published, pinhole from the FOV

No image is resampled for the networks' inputs: thermal stays as stored and events keep their native
size. The geometry decides (1) which part of each sensor's image each label zone covers, (2) where one
branch's feature map lands in the other's when they are joined, (3) the thermal-pixel footprints for
"shrink events at the input". The rig decides which view the thermal input lives in:

  m2dgr          thermal's own full view (SURA-style; the default). Zones = the RGB thirds seen in it.
  m2dgr_rgbview  thermal cut to the RGB view (labels' own thirds); for the context ablation.
  device         the wearable thermal's own view; labels arrive in it through the handheld-camera
                 homography (homography_tool_SURA), as in the VCIP paper.

Depth: cameras at different positions see a near object at different image positions (parallax), and
one fixed mapping can only be exact at one distance. We map at Z0 = 2 m. The error grows with
|1/Z - 1/Z0|; for obstacles anywhere from 1 m to far away its worst case is smallest at Z0 = 2 m
(1/Z0 halfway between 1/1 m and 1/infinity). On M2DGR (17 cm from RGB to each sensor) that worst case
is 0.66 of a 6 x 8 feature cell; on a wearable with sensors ~3 cm apart it is ~0.1 cell.

What stays unknown (say so in the paper): M2DGR's extrinsics look nominal (identical rotations,
mirrored offsets), and the event camera's intrinsics and distortion are not published.

    python registration.py                    # prints coverage and parallax for the M2DGR rig
    python registration.py --figure out.png   # overlay of registered thermal + events on a sample
"""
import argparse
from dataclasses import dataclass, field

import numpy as np

REF_THERMAL = (24, 32)          # (h, w): the MLX90640 grid
Z0 = 2.0                        # metres: the distance the mapping is exact at (see above)


@dataclass
class Camera:
    """Pinhole + radial distortion (OpenCV's k1, k2), at its full native resolution.
    pos: optical centre in metres, in the reference camera's axes (x right, y down, z forward);
    all cameras face the same way (true for M2DGR's calibration; set R if a rig differs)."""
    size: tuple                  # (w, h) pixels
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    pos: tuple = (0.0, 0.0, 0.0)
    R: np.ndarray = field(default_factory=lambda: np.eye(3))  # reference axes -> this camera's axes

    @classmethod
    def from_fov(cls, size, hfov_deg, vfov_deg, **kw):
        """Pinhole with the centre in the middle, for sensors without published intrinsics."""
        w, h = size
        return cls(size, w / 2 / np.tan(np.radians(hfov_deg) / 2), h / 2 / np.tan(np.radians(vfov_deg) / 2),
                   (w - 1) / 2, (h - 1) / 2, **kw)

    def distort(self, x, y):
        r2 = x * x + y * y
        f = 1 + self.k1 * r2 + self.k2 * r2 * r2
        return x * f, y * f

    def undistort(self, xd, yd, iters=20):
        x, y = xd.copy(), yd.copy()
        for _ in range(iters):
            r2 = x * x + y * y
            f = 1 + self.k1 * r2 + self.k2 * r2 * r2
            x, y = xd / f, yd / f
        return x, y

    def pixel_to_ray(self, u, v):
        return self.undistort((u - self.cx) / self.fx, (v - self.cy) / self.fy)

    def project(self, P):
        """P: (..., 3) points in this camera's frame -> (u, v) pixels; NaN behind the camera."""
        z = np.where(P[..., 2] > 1e-6, P[..., 2], np.nan)
        x, y = self.distort(P[..., 0] / z, P[..., 1] / z)
        return self.fx * x + self.cx, self.fy * y + self.cy


_M2DGR = dict(
    # calib/calibration_results.txt (github.com/SJTU-ViSYS/M2DGR). Positions: LiDAR y -> camera -x.
    rgb=Camera((640, 480), 617.971050917033, 616.445131524790, 327.710279392468, 253.976983707814,
               0.148000794688248, -0.217835187249065, pos=(-0.00065, 0.0, 0.0)),
    thermal=Camera((640, 512), 435.836180277211, 435.909430631362, 324.452753232850, 255.554320082190,
                   -0.436107594318055, 0.166413618922992, pos=(-0.17065, 0.0, 0.0)),
    # no event intrinsics in the calibration file; the paper's Table II gives 65.2 x 51.3 deg
    event=Camera.from_fov((640, 480), 65.2, 51.3, pos=(0.17065, 0.0, -0.00018)),
    event_binning=2,              # the caches bin 640 x 480 events down to 320 x 240 (simulate.py)
    labels="rgb",                 # the camera the YOLO labels (zone thirds) come from
)

RIGS = {
    # SURA-style (default): the full thermal view is the reference, as stored in the caches (no rebuild).
    # Events are mapped into it; the zones are the RGB thirds as they fall in the thermal view, so the
    # zone head pools over exactly what the labels describe and the outer ring is context only.
    "m2dgr": dict(_M2DGR, reference="thermal"),
    # Everything cut to the RGB view (the labels' own thirds); needs add_registered_thermal.py for
    # full-resolution thermal.
    "m2dgr_rgbview": dict(_M2DGR, reference="rgb"),
    # Fill in when the device is calibrated (Muglikar 2021 / OLED-checkerboard slides). Until then this
    # rig refuses to run. MLX90640 comes as 110 x 75 deg (BAA) or 55 x 35 deg (BAB); GenX320 is 320 x 320.
    # Labels come into the thermal view through the handheld-camera homography, so labels = "thermal".
    "device": dict(reference="thermal", thermal=None, event=None, event_binning=1, labels="thermal"),
}


def _rig(name):
    rig = RIGS[name]
    if any(rig.get(k, 0) is None for k in ("thermal", "event")):
        raise SystemExit(f"rig '{name}' has no calibration yet: fill in RIGS['{name}'] in registration.py")
    return rig


def _ref_rays(ref, hw, offset=(0.0, 0.0)):
    """Rays (undistorted, normalised) through the centres of an hw grid laid over the reference image
    (offset: a shift in cells, for sampling several points inside each cell)."""
    h, w = hw
    W, H = ref.size
    u = (np.arange(w) + 0.5 + offset[0]) * W / w - 0.5
    v = (np.arange(h) + 0.5 + offset[1]) * H / h - 0.5
    uu, vv = np.meshgrid(u, v)
    return ref.pixel_to_ray(uu, vv)


def _to_camera(ref, cam, x, y, z0=Z0):
    """Reference rays at depth z0 -> pixel coordinates in `cam`."""
    P = np.stack([x * z0, y * z0, np.full_like(x, z0)], -1)
    P = (P - np.asarray(cam.pos) + np.asarray(ref.pos)) @ cam.R.T
    return cam.project(P)


class Registration:
    """Fixed geometry between the sensors' native images and the label camera.

    Nothing is resampled at load time: thermal stays as stored (its full view) and every event input keeps
    its native size (320 x 240 binned on M2DGR; all 320 x 320 on the device). The geometry is used in
    three places only:
      - zone_membership(view, h, w): which part of a sensor's own image each label zone covers (the label
        camera's thirds x halves seen in that sensor's view, SURA-style; the rest is context);
      - sampling_grid(...): where one sensor's feature map lands in the other's, for joining branches;
      - area_matrix(...): sums of raw event counts over each thermal pixel's footprint ("shrink at input").
    Views: "thermal" = the image the thermal input lives in (the reference camera's view), "event" = the
    event camera's own image."""

    def __init__(self, rig="m2dgr", z0=Z0, event_hw=None):
        self.name, self.z0 = rig, z0
        self.key = f"{rig}@{z0:g}m"          # stored with registered thermal, so a cache built for another rig/z0 is not used
        r = _rig(rig)
        self.ref = r[r["reference"]]
        self.thermal_cam, self.event_cam, self.bin = r["thermal"], r["event"], r["event_binning"]
        self.label_cam = r[r["labels"]]
        self.thermal_is_ref = r["reference"] == "thermal"
        self.event_hw = event_hw or (self.event_cam.size[1] // self.bin, self.event_cam.size[0] // self.bin)
        self.cams = {"thermal": self.ref, "event": self.event_cam}
        self._thermal_cache_map()

    # ---------------------------------------------------------------- geometry
    def _grid(self, view, hw, offset=(0.0, 0.0)):
        """Raw pixel coordinates (u, v) of the centres of an hw grid laid over a view's whole image."""
        cam = self.cams[view]
        h, w = hw
        W, H = cam.size
        u = (np.arange(w) + 0.5 + offset[0]) * W / w - 0.5
        v = (np.arange(h) + 0.5 + offset[1]) * H / h - 0.5
        return np.meshgrid(u, v)

    def _map(self, a, b, u, v):
        """Pixels of camera a -> pixels of camera b, for points at depth z0 in front of camera a."""
        x, y = a.pixel_to_ray(u, v)
        P = np.stack([x * self.z0, y * self.z0, np.full_like(x, self.z0)], -1) @ a.R
        return b.project((P + np.asarray(a.pos) - np.asarray(b.pos)) @ b.R.T)

    def zone_membership(self, view, h, w, k=4):
        """(6, h * w): fraction of each cell of an h x w grid over `view`'s image (k x k sample points) in
        each label zone (label camera's thirds x halves, at depth z0). Unseen by the label camera: no zone."""
        out = np.zeros((6, h * w))
        cell = np.arange(h * w).reshape(h, w)
        W, H = self.label_cam.size
        for oy in (np.arange(k) + 0.5) / k - 0.5:
            for ox in (np.arange(k) + 0.5) / k - 0.5:
                u, v = self._grid(view, (h, w), (ox, oy))
                lu, lv = self._map(self.cams[view], self.label_cam, u, v)
                ok = np.isfinite(lu) & (lu >= -0.5) & (lu < W - 0.5) & (lv >= -0.5) & (lv < H - 0.5)
                z = np.floor((lv + 0.5) / H * 2) * 3 + np.floor((lu + 0.5) / W * 3)
                np.add.at(out, (z[ok].astype(int), cell[ok]), 1.0 / (k * k))
        return out

    def footprint(self, src_view, src_hw, dst_view, dst_hw):
        """How many src cells one dst cell covers (median and max), via finite differences of the map."""
        u, v = self._grid(dst_view, dst_hw)
        su, sv = self._map(self.cams[dst_view], self.cams[src_view], u, v)
        W, H = self.cams[src_view].size
        su, sv = su * src_hw[1] / W, sv * src_hw[0] / H
        a = np.abs(np.gradient(su, axis=1) * np.gradient(sv, axis=0) - np.gradient(sv, axis=1) * np.gradient(su, axis=0))
        return a

    def sampling_grid(self, src_view, src_hw, dst_view, dst_hw):
        """For torch grid_sample (align_corners=False): (dst_h * k, dst_w * k, 2) normalised src coordinates
        of k x k points in every dst cell, and k. Bilinear samples averaged over k x k points = the mean
        of the src map over the dst cell's footprint; k grows with the footprint so no src cell is skipped.
        Points outside the src image sample zeros (and count as uncovered)."""
        a = self.footprint(src_view, src_hw, dst_view, dst_hw)
        k = max(1, int(np.ceil(np.sqrt(np.nanmax(a)))))
        u, v = self._grid(dst_view, (dst_hw[0] * k, dst_hw[1] * k))
        su, sv = self._map(self.cams[dst_view], self.cams[src_view], u, v)
        W, H = self.cams[src_view].size
        g = np.stack([(su + 0.5) / W * 2 - 1, (sv + 0.5) / H * 2 - 1], -1)
        return np.nan_to_num(g, nan=-3.0).astype(np.float32), k

    def area_matrix(self, src_view, src_hw, dst_view, dst_hw):
        """Sparse (dst cells x src cells): sum of the src image over each dst cell's footprint (counts are
        kept: a dst cell holds the events that fell on its patch of the world). Built from the same k x k
        bilinear samples, scaled by the footprint area."""
        import scipy.sparse as sp
        a = self.footprint(src_view, src_hw, dst_view, dst_hw)
        g, k = self.sampling_grid(src_view, src_hw, dst_view, dst_hw)
        sh, sw = src_hw
        x = (g[..., 0] + 1) / 2 * sw - 0.5
        y = (g[..., 1] + 1) / 2 * sh - 0.5
        dh, dw = dst_hw
        cell = np.repeat(np.repeat(np.arange(dh * dw).reshape(dh, dw), k, 0), k, 1)
        area = np.repeat(np.repeat(a, k, 0), k, 1)
        x0, y0 = np.floor(x), np.floor(y)
        rows, cols, vals = [], [], []
        for dx in (0, 1):
            for dy in (0, 1):
                wgt = (1 - np.abs(x - (x0 + dx))) * (1 - np.abs(y - (y0 + dy))) * area / (k * k)
                cx, cy = (x0 + dx).astype(np.int64), (y0 + dy).astype(np.int64)
                ok = np.isfinite(wgt) & (wgt > 0) & (cx >= 0) & (cx < sw) & (cy >= 0) & (cy < sh)
                rows.append(cell[ok]); cols.append((cy * sw + cx)[ok]); vals.append(wgt[ok])
        M = sp.csr_matrix((np.concatenate(vals).astype(np.float32), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(dh * dw, sh * sw))
        M.sum_duplicates()
        return M

    # ---------------------------------------------------------------- thermal
    def _thermal_cache_map(self):
        u, v = self._grid("thermal", REF_THERMAL)
        u, v = self._map(self.ref, self.thermal_cam, u, v)
        W, H = self.thermal_cam.size
        # cache pixel (i, j) covers raw pixels [j*W/32, (j+1)*W/32): its centre is at (j + 0.5) * W/32 - 0.5
        self.th_u = (u + 0.5) * REF_THERMAL[1] / W - 0.5
        self.th_v = (v + 0.5) * REF_THERMAL[0] / H - 0.5
        self.thermal_ok = (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)

    def thermal_from_cache(self, th):
        """(n, 24, 32) thermal as stored (whole thermal view) -> (n, 24, 32) on the reference view."""
        if self.thermal_is_ref:
            return th.astype(np.float32)        # the cache already is the thermal view
        h, w = th.shape[-2:]
        u, v = np.clip(self.th_u, 0, w - 1), np.clip(self.th_v, 0, h - 1)
        u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
        u1, v1 = np.minimum(u0 + 1, w - 1), np.minimum(v0 + 1, h - 1)
        a, b = u - u0, v - v0
        out = ((1 - a) * (1 - b) * th[..., v0, u0] + a * (1 - b) * th[..., v0, u1] +
               (1 - a) * b * th[..., v1, u0] + a * b * th[..., v1, u1])
        return out.astype(np.float32)

    def thermal_maps(self, ss=8):
        """For rebuilding caches from raw frames (rig m2dgr_rgbview): cv2.remap maps (float32) that render
        the reference view at ss x the 24 x 32 grid from a raw thermal frame; then area-average to 24 x 32."""
        u, v = self._grid("thermal", (REF_THERMAL[0] * ss, REF_THERMAL[1] * ss))
        u, v = self._map(self.ref, self.thermal_cam, u, v)
        return u.astype(np.float32), v.astype(np.float32)

    def label_to_view(self, view, u, v):
        """Label-camera pixels -> a view's pixels (at depth z0), e.g. to draw YOLO boxes."""
        return self._map(self.label_cam, self.cams[view], np.asarray(u, float), np.asarray(v, float))

    # ---------------------------------------------------------------- diagnostics
    def report(self):
        lines = [f"rig {self.name}: thermal input = the {RIGS[self.name]['reference']} camera's view; events "
                 f"native ({self.event_hw[1]} x {self.event_hw[0]}); exact at {self.z0} m"]
        for view, hw in (("thermal", REF_THERMAL), ("event", self.event_hw)):
            m = self.zone_membership(view, *hw)
            lines.append(f"  label zones cover {100 * m.sum() / (hw[0] * hw[1]):.0f}% of the {view} image "
                         f"(the rest: context only)")
        g, _ = self.sampling_grid("event", self.event_hw, "thermal", (6, 8))
        inside = (np.abs(g) <= 1).all(-1).mean()
        lines.append(f"  event view covers {100 * inside:.0f}% of the thermal image (6 x 8 join grid)")
        f = self.thermal_cam.fx * REF_THERMAL[1] / self.thermal_cam.size[0]
        for nm, a, b in (("thermal-event", self.thermal_cam, self.event_cam),
                         ("thermal-labels", self.thermal_cam, self.label_cam)):
            base = np.linalg.norm(np.asarray(a.pos) - np.asarray(b.pos))
            errs = [f"{Z:g} m: {f * base * abs(1 / Z - 1 / self.z0) / 4:.2f}" for Z in (1, 1.5, 2, 3, 5, 1e9)]
            lines.append(f"  {nm}: {100 * base:.0f} cm apart; misalignment in 6 x 8 cells at "
                         + ", ".join(errs).replace("1e+09 m", "far"))
        return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rig", default="m2dgr")
    ap.add_argument("--z0", type=float, default=Z0)
    ap.add_argument("--figure", default="", help="save an overlay figure here (needs the cache)")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--recording", default="hall_02")
    ap.add_argument("--sample", type=int, default=200)
    args = ap.parse_args()
    reg = Registration(args.rig, args.z0, (240, 320))
    print(reg.report())
    if args.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import csv
        import dataset
        from pathlib import Path
        rec = dataset.load_recording(Path(args.cache) / args.recording, history=6)
        i = args.sample
        ev = rec["hist"][i].sum(0).sum(0).astype(np.float32)            # 240 ms of events, both polarities
        th = reg.thermal_from_cache(rec["thermal"][i][None])[0]
        bf = Path(args.cache) / args.recording / "boxes.csv"
        boxes = [r for r in csv.DictReader(open(bf)) if int(r["sample"]) == int(rec["sample"][i])
                 and float(r["conf"]) >= 0.25] if bf.exists() else []
        norm = lambda a: np.clip(np.log1p(a) / max(np.percentile(np.log1p(a), 99.5), 1e-6), 0, 1)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        t = np.linspace(0, 1, 30)
        for a, view, img, cmap in ((ax[0], "thermal", th, "inferno"), (ax[1], "event", norm(ev), "gray_r")):
            W, H = reg.cams[view].size
            a.imshow(img, cmap=cmap, extent=(0, W, H, 0))
            for b in boxes:
                x1, y1, x2, y2 = (float(b[k]) for k in ("x1", "y1", "x2", "y2"))
                bu = np.concatenate([x1 + (x2 - x1) * t, np.full(30, x2), x2 - (x2 - x1) * t, np.full(30, x1)])
                bv = np.concatenate([np.full(30, y1), y1 + (y2 - y1) * t, np.full(30, y2), y2 - (y2 - y1) * t])
                pu, pv = reg.label_to_view(view, bu, bv)
                a.plot(pu, pv, color="lime", lw=1.5)
            m = reg.zone_membership(view, 120, 160, k=1).reshape(6, 120, 160)
            zid = np.where(m.sum(0) > 0, m.argmax(0), -1)
            a.contour(np.linspace(0, W, 160), np.linspace(0, H, 120), zid, levels=[-0.5, 0.5, 1.5, 2.5, 3.5, 4.5],
                      colors="c", linewidths=1, linestyles="--")
            a.set_xlim(0, W); a.set_ylim(H, 0); a.set_xticks([]); a.set_yticks([])
            a.set_title(f"{view} (native image): label zones and boxes moved into it")
        fig.suptitle("green: YOLO boxes from RGB (the labels); cyan: the six zone cells (outside: context only)",
                     y=0.03, fontsize=9)
        fig.tight_layout()
        fig.savefig(args.figure, dpi=110)
        print(f"wrote {args.figure}")


if __name__ == "__main__":
    main()
