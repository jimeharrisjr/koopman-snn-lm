"""Report for docs/29: GRU baselines at 20 epochs against the 20-epoch SNN sweep.

usage: gru20_report.py   (from the repository root; Markdown on stdout)
Reads results/gru20.tsv, results/rung3-gru.tsv, results/sweep-gru.tsv,
results/sweep20-arms.tsv and results/rung5-arms.tsv.
"""
import math


def rows(path):
    return [l.rstrip("\n").split("\t") for l in open(path) if l.strip()]


def gru_table(paths):
    """hidden -> dict for the three seeds at the rate chosen on seed 0's validation BPC."""
    rs = [r for p in paths for r in rows(p)]
    out = {}
    for h in (32, 64, 128, 292):
        s0 = [r for r in rs if int(r[0]) == h and int(r[2]) == 0]
        best = min(s0, key=lambda r: float(r[4]))[1]
        sel = sorted((r for r in rs if int(r[0]) == h and r[1] == best), key=lambda r: int(r[2]))
        assert len(sel) == 3, (h, len(sel))
        curves = [[float(x) for x in r[7].split(",")] for r in sel]
        out[h] = dict(
            lr=best, params=int(sel[0][3]),
            valid=[float(r[4]) for r in sel], test=[float(r[5]) for r in sel],
            last=[c[-2] - c[-1] for c in curves],
            other=[(r[1], float(r[4]), float(r[5])) for r in s0 if r[1] != best],
        )
    return out


def mean(x):
    return sum(x) / len(x)


def gru_ledger(h):
    return (4.5 * (3 * h * h + 30 * h) + 0.9 * 3 * h) / 1000


def snn_ledger(n, rate):
    return (4.5 * 32 * n + 0.9 * (1 + rate * n) * n) / 1000


def energy_at(pts, bpc):
    pts = sorted(pts)
    for (b0, e0), (b1, e1) in zip(pts, pts[1:]):
        if b0 <= bpc <= b1:
            f = (bpc - b0) / (b1 - b0)
            return math.exp(math.log(e0) + f * (math.log(e1) - math.log(e0)))
    return None


g10 = gru_table(["results/rung3-gru.tsv", "results/sweep-gru.tsv"])
g20 = gru_table(["results/gru20.tsv"])
snn_rows = rows("results/sweep20-arms.tsv") + [r for r in rows("results/rung5-arms.tsv") if r[0] == "E1024x20-s0"]
snn = {}
for n in (128, 256, 512, 1024):
    sel = [r for r in snn_rows if r[0].startswith(f"E{n}x20-s")]
    assert len(sel) == 3, n
    snn[n] = dict(params=int(sel[0][1]), test=[float(r[4]) for r in sel], rate=mean([float(r[6]) for r in sel]))

print("# GRU baselines at 20 epochs\n")
print("## Per-seed results, 20 epochs\n\n| hidden | rate | seed | valid | test | last-epoch gain |\n|---|---|---|---|---|---|")
for h, g in g20.items():
    for s in range(3):
        print(f"| {h} | {g['lr']} | {s} | {g['valid'][s]:.4f} | {g['test'][s]:.4f} | {g['last'][s]:+.4f} |")
    for lr, v, t in g["other"]:
        print(f"| {h} | {lr} (not chosen) | 0 | {v:.4f} | {t:.4f} | |")

print("\n## Gain from the longer schedule\n\n| hidden | chosen rate | 10-epoch mean test | 20-epoch mean test | 20-epoch seed range | gain | larger seed range | under-trained by the rule |\n|---|---|---|---|---|---|---|---|")
for h in g20:
    a, b = g10[h]["test"], g20[h]["test"]
    d, band = mean(a) - mean(b), max(max(a) - min(a), max(b) - min(b))
    print(f"| {h} | {g20[h]['lr']} | {mean(a):.4f} | {mean(b):.4f} | {max(b) - min(b):.4f} | {d:+.4f} | {band:.4f} | {'yes' if d > 0.01 and d > band else 'no'} |")

print("\n## Equal-quality ledger ratio, both models at 20 epochs\n\n| N | SNN mean test | SNN ledger nJ | GRU nJ at equal BPC | mean ratio | conservative ratio | margin (≤ 0.5) | mean ratio against 10-epoch GRUs (`docs/28`) |\n|---|---|---|---|---|---|---|---|")
ratio, met = {}, 0
for n, s in snn.items():
    e = snn_ledger(n, s["rate"])
    cells = []
    for g in (g20, g10):
        ge = energy_at([(mean(x["test"]), gru_ledger(h)) for h, x in g.items()], mean(s["test"]))
        cells.append((ge, e / ge if ge else None))
    gc = energy_at([(min(x["test"]), gru_ledger(h)) for h, x in g20.items()], max(s["test"]))
    cr = e / gc if gc else None
    ratio[n] = cells[0][1]
    met += cr is not None and cr <= 0.5
    f = lambda x, p: "—" if x is None else f"{x:.{p}f}"
    print(f"| {n} | {mean(s['test']):.4f} | {e:.1f} | {f(cells[0][0], 1)} | {f(cells[0][1], 3)} | {f(cr, 3)} | "
          f"{'not testable' if cr is None else 'met' if cr <= 0.5 else 'not met'} | {f(cells[1][1], 3)} |")
print(f"\nConservative ratio at most 0.5 at {met} of 4 sizes: the ledger margin is "
      f"{'met' if met >= 3 else 'NOT met'} at three quality levels by the registered reading.")
if ratio[256] and ratio[1024]:
    d = ratio[256] - ratio[1024]
    print(f"\nTrend: mean ratio {ratio[256]:.3f} at N = 256 and {ratio[1024]:.3f} at N = 1024; lower by {d:+.3f} "
          f"(threshold 0.05). The ratio {'improves' if d > 0.05 else 'does not improve'} with size by the rule.")

print("\n## Matched parameters, both at 20 epochs (descriptive)\n\n| SNN | GRU | SNN parameters | GRU parameters | SNN test | GRU test | SNN worse by | ledger ratio |\n|---|---|---|---|---|---|---|---|")
for n, h in ((128, 64), (256, 128), (512, 292)):
    s, g = snn[n], g20[h]
    print(f"| {n} | {h} | {s['params']} | {g['params']} | {mean(s['test']):.4f} | {mean(g['test']):.4f} | "
          f"{mean(s['test']) - mean(g['test']):+.4f} | {snn_ledger(n, s['rate']) / gru_ledger(h):.3f} |")
