"""Draws the E1 ranking chart straight from this folder's files (no numbers typed by hand).

- F1 and its 95% CI come from metrics.csv (macro_f1, f1_lo, f1_hi).
- CPU time per prediction comes from metrics.csv (cpu_ms): one forward pass, batch 1, one CPU thread,
  not counting building the input from events (as summary.md says).
- "better / worse than count_40" comes from the ✓ / ✗ marks in summary.md, which the training
  script adds when the paired Δ F1 CI is entirely above / below 0.
Output: e1_ranking.svg (opens in a browser; can be inserted in Word / PowerPoint / Google Slides).
Run: python make_e1_chart.py
"""
import csv
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).parent
BASE = "count_40"

rows = list(csv.DictReader(open(HERE / "metrics.csv", encoding="utf-8")))
models = [r for r in rows if r["group"] in ("E1", "paper")]  # event-only inputs = the E1 question
names = {m["model"] for m in models}

verdict = {}
for line in open(HERE / "summary.md", encoding="utf-8"):
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    # only the comparison tables (5th column is the Δ F1 vs count_40); later tables reuse the names
    if (len(cells) >= 5 and cells[0] in names and cells[0] not in verdict
            and re.match(r"^[+-]\d\.\d{3} \[", cells[4])):
        verdict[cells[0]] = "better" if "✓" in cells[4] else "worse" if "✗" in cells[4] else "same"
verdict[BASE] = "base"
missing = [m for m in names if m not in verdict]
assert not missing, f"no Δ verdict found in summary.md for {missing}"

models.sort(key=lambda r: float(r["macro_f1"]), reverse=True)
seeds = json.load(open(HERE / "config.json"))["seeds"]
seed_txt = f"{seeds} seed" + ("s" if seeds > 1 else "")
base_f1 = next(float(r["macro_f1"]) for r in models if r["model"] == BASE)

COL = {"better": "#2a78d6", "same": "#8a8983", "worse": "#e34948", "base": "#0b0b0b"}
INK, INK2, GRID, SURF, BAR = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#8a8983"

W, left, top, row_h = 1120, 190, 118, 26
f1_l, f1_r = left, 700          # F1 panel
cpu_l, cpu_r = 800, 1050        # CPU-time panel (log scale)
n = len(models)
bottom = top + row_h * n
H = bottom + 70
x0, x1 = 0.26, 0.35
sx = lambda v: f1_l + (v - x0) / (x1 - x0) * (f1_r - f1_l)
c0, c1 = 1.0, 10_000.0          # 1 ms .. 10 s
cx = lambda ms: cpu_l + (math.log10(ms) - math.log10(c0)) / (math.log10(c1) - math.log10(c0)) * (cpu_r - cpu_l)
fmt_ms = lambda ms: f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms" if ms >= 10 else f"{ms:.1f} ms"

o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="100%" '
     f'font-family="Segoe UI, Helvetica, Arial, sans-serif">',
     f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
     f'<text x="24" y="34" font-size="20" font-weight="600" fill="{INK}">E1: which event input works best, and at what cost?</text>',
     f'<text x="24" y="58" font-size="13" fill="{INK2}">{len(models)} event-only inputs, tested on a held-out place type, {seed_txt}. '
     f'Left: macro F1 with 95% CI, colour = paired Δ F1 vs count_40. Right: CPU time per prediction.</text>']
lx = 24
for key, label in (("better", "better than count_40 (CI above 0)"), ("same", "no clear difference"),
                   ("worse", "worse than count_40 (CI below 0)")):
    o.append(f'<circle cx="{lx + 5}" cy="80" r="5" fill="{COL[key]}"/>'
             f'<text x="{lx + 15}" y="84" font-size="12" fill="{INK2}">{label}</text>')
    lx += 15 + 7 * len(label) + 24

# F1 panel: grid, axis, baseline
for i in range(10):
    v = round(x0 + i * 0.01, 2)
    x = sx(v)
    o.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{bottom}" stroke="{GRID}"/>'
             f'<text x="{x:.1f}" y="{bottom + 18}" font-size="11" fill="{INK2}" text-anchor="middle">{v:.2f}</text>')
o.append(f'<text x="{(f1_l + f1_r) / 2:.0f}" y="{H - 18}" font-size="12" fill="{INK2}" '
         f'text-anchor="middle">Macro F1 in a new place (higher is better)</text>')
bx = sx(base_f1)
o.append(f'<line x1="{bx:.1f}" y1="{top - 6}" x2="{bx:.1f}" y2="{bottom}" stroke="{INK2}" '
         f'stroke-width="1.5" stroke-dasharray="4 4"/>'
         f'<text x="{bx + 6:.1f}" y="{top - 10}" font-size="11" fill="{INK2}">count_40 = {base_f1:.3f}</text>')

# CPU panel: log grid and axis
for ms, lab in ((1, "1 ms"), (10, "10 ms"), (100, "0.1 s"), (1000, "1 s"), (10000, "10 s")):
    x = cx(ms)
    o.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{bottom}" stroke="{GRID}"/>'
             f'<text x="{x:.1f}" y="{bottom + 18}" font-size="11" fill="{INK2}" text-anchor="middle">{lab}</text>')
o.append(f'<text x="{(cpu_l + cpu_r) / 2:.0f}" y="{H - 18}" font-size="12" fill="{INK2}" '
         f'text-anchor="middle">CPU time per prediction (log scale, lower is better)</text>')

for i, r in enumerate(models):
    y = top + row_h * i + row_h / 2
    f, lo, hi, ms = float(r["macro_f1"]), float(r["f1_lo"]), float(r["f1_hi"]), float(r["cpu_ms"])
    c = COL[verdict[r["model"]]]
    weight = "600" if r["model"] == BASE else "400"
    bw = max(cx(ms) - cpu_l, 2)
    o.append(f'<g><title>{r["model"]}: F1 {f:.3f} [{lo:.3f}, {hi:.3f}], CPU {ms:.2f} ms</title>'
             f'<text x="{left - 12}" y="{y + 4:.1f}" font-size="12.5" font-weight="{weight}" fill="{INK}" '
             f'text-anchor="end">{r["model"]}</text>'
             f'<line x1="{sx(lo):.1f}" y1="{y:.1f}" x2="{sx(hi):.1f}" y2="{y:.1f}" stroke="{c}" stroke-width="2" '
             f'stroke-linecap="round"/>'
             f'<circle cx="{sx(f):.1f}" cy="{y:.1f}" r="5" fill="{c}" stroke="{SURF}" stroke-width="2"/>'
             f'<text x="{f1_r + 12}" y="{y + 4:.1f}" font-size="12" fill="{INK2}">{f:.3f}</text>'
             f'<rect x="{cpu_l}" y="{y - 7:.1f}" width="{bw:.1f}" height="14" rx="3" fill="{BAR}"/>'
             f'<text x="{cpu_l + bw + 6:.1f}" y="{y + 4:.1f}" font-size="12" fill="{INK2}">{fmt_ms(ms)}</text></g>')
o.append("</svg>")
(HERE / "e1_ranking.svg").write_text("\n".join(o), encoding="utf-8")
print("wrote", HERE / "e1_ranking.svg")
for r in models:
    print(f'{r["model"]:20s} F1 {float(r["macro_f1"]):.4f} [{r["f1_lo"]}, {r["f1_hi"]}] '
          f'{verdict[r["model"]]:6s} cpu {float(r["cpu_ms"]):.2f} ms')
