"""Checks Jana's oracle point from predictions.csv: how much of 'thermal OR events' is real
complementary information, and how much any second guess would give anyway."""
import csv, random
from collections import defaultdict
rows = list(csv.DictReader(open("predictions.csv", encoding="utf-8")))
n = len(rows)
acc = lambda col: sum(r[col] == r["truth"] for r in rows) / n
orc = lambda a, b: sum(r[a] == r["truth"] or r[b] == r["truth"] for r in rows) / n
print(f"zones: {n}")
print(f"thermal alone                  {acc('pred_thermal'):.3f}")
print(f"count_40 alone                 {acc('pred_count_40'):.3f}")
print(f"oracle thermal | count_40      {orc('pred_thermal','pred_count_40'):.3f}")
print(f"oracle thermal | fixed_n_200k  {orc('pred_thermal','pred_fixed_n_200k'):.3f}")
print(f"oracle thermal | majority      {orc('pred_thermal','pred_majority'):.3f}   (second guess = always 'clear')")
print(f"oracle thermal | thermal_x2    {orc('pred_thermal','pred_thermal_x2'):.3f}   (second guess = another thermal model)")
# control: count_40's predictions shuffled within each recording (same class mix, no link to the input)
random.seed(0)
by = defaultdict(list)
for i, r in enumerate(rows): by[(r["recording"], r["zone"])].append(i)
vals = []
for _ in range(20):
    sh = [None] * n
    for idx in by.values():
        p = [rows[i]["pred_count_40"] for i in idx]; random.shuffle(p)
        for i, v in zip(idx, p): sh[i] = v
    vals.append(sum(r["pred_thermal"] == r["truth"] or s == r["truth"] for r, s in zip(rows, sh)) / n)
print(f"oracle thermal | count_40 SHUFFLED {sum(vals)/len(vals):.3f}   (events with the link to the scene broken, mean of 20)")
