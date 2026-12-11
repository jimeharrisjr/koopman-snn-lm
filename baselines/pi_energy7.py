"""Measured energy of the lean f32 and f64 inference paths on the Raspberry Pi.
Protocol: docs/23-f32-energy-preregistration.md.

usage: pi_energy7.py
Run from the repository root on the Mac. Needs the `rpi5-red` SSH alias and
the `fnb58` tool (the owner's fnb58-power skill). Writes
results/f32-energy/<label>.{json,csv,log} and results/f32-energy.tsv.
"""
import json
import math
import os
import re
import subprocess
import sys

FNB58 = os.path.expanduser("~/.claude/skills/fnb58-power/scripts/fnb58")
HOST, REMOTE_DIR, OUT = "rpi5-red", "claude-work/koopman-snn-lm", "results/f32-energy"
SNN = [("128", "models/sweep/E128-s0.bin"), ("256", "models/sweep/E256-s0.bin"),
       ("512", "models/rung4/E-s0.bin"), ("1024", "models/sweep/E1024-s0.bin")]
GRU = ["32", "64", "128", "292"]
CONFIGS = []  # name, kind, weights, neurons or hidden size
for p in ("f32", "f64"):
    CONFIGS += [(f"snn-E{n}-{p}", f"snn-e-{p}", w, n) for n, w in SNN]
    CONFIGS += [(f"gru{h}-{p}", f"gru-{p}", f"models/gru-{h}-s0.bin", h) for h in GRU]
MAX_IDLE_SD = 0.4
BENCH = re.compile(r"BENCH kind=\S+ chars=(\d+) seconds=([\d.]+) chars_per_s=(\d+) test_bpc=([\d.]+) mean_spikes=([\d.]+)")


def bench_cmd(kind, weights, arg, passes):
    return (f"cd {REMOTE_DIR} && ./target/release/infer_bench {kind} {weights} {arg} "
            f"data/text8-10M {passes}; vcgencmd get_throttled")


def calibrate():
    # Resume: reuse the pass counts of an interrupted session.
    prior = "results/f32-energy-run.txt"
    if os.environ.get("RESUME") and os.path.exists(prior):
        found = dict(re.findall(r"calibration (\S+): .* -> (\d+) passes", open(prior).read()))
        if len(found) == len(CONFIGS):
            return {k: int(v) for k, v in found.items()}
    passes = {}
    for name, kind, w, arg in CONFIGS:
        out = subprocess.run(["ssh", HOST, bench_cmd(kind, w, arg, 1)], capture_output=True, text=True).stdout
        m = BENCH.search(out)
        passes[name] = max(1, math.ceil(60.0 / float(m.group(2))))
        print(f"calibration {name}: one pass {m.group(2)} s, test BPC {m.group(4)} -> {passes[name]} passes", flush=True)
    return passes


def measure(rnd, cfg, passes, attempt):
    name, kind, w, arg = cfg
    label = f"r{rnd}-{name}" + ("" if attempt == 0 else "-retry")
    rc = 0
    for _ in range(4):  # a dropped meter link leaves no summary: wait and repeat
        if os.path.exists(f"{OUT}/{label}.json"):
            break
        rc = subprocess.run([FNB58, "measure", "--host", HOST, "--label", label, "--out", OUT,
                             "--idle", "30", "--cooldown", "30", "--",
                             bench_cmd(kind, w, arg, passes)]).returncode
        if not os.path.exists(f"{OUT}/{label}.json"):
            print(f"NO SUMMARY for {label} (meter link); waiting 60 s", flush=True)
            subprocess.run(["sleep", "60"])
    res = json.load(open(f"{OUT}/{label}.json"))
    log = open(f"{OUT}/{label}.log").read()
    m = BENCH.search(log)
    throttled = re.search(r"throttled=(\S+)", log)
    problems = list(res["problems"])
    if res["idle_before"]["sd_w"] > MAX_IDLE_SD:
        problems.append(f"idle-before sd {res['idle_before']['sd_w']:.2f} W")
    if not throttled or throttled.group(1) != "0x0":
        problems.append(f"throttled={throttled.group(1) if throttled else 'unknown'}")
    if not m:
        problems.append("no BENCH line")
        return label, None, problems
    chars, secs = int(m.group(1)), float(m.group(2))
    row = {
        "label": label, "config": name, "round": rnd, "passes": passes, "chars": chars,
        "seconds": secs, "chars_per_s": chars / secs, "test_bpc": float(m.group(4)),
        "mean_spikes": float(m.group(5)), "wall_s": res["duration_s"],
        "idle_w": res["idle_before"]["mean_w"], "idle_sd_w": res["idle_before"]["sd_w"], "load_w": res["load"]["mean_w"],
        "idle_after_w": res["idle_after"]["mean_w"], "net_w": res["net_power_w"],
        "net_j_per_char": res["net_power_w"] * secs / chars,
        "gross_j_per_char": res["load"]["mean_w"] * secs / chars,
        "valid": not problems, "problems": "; ".join(problems),
    }
    assert rc in (0, 3)
    return label, row, problems


def main():
    os.makedirs(OUT, exist_ok=True)
    passes = calibrate()
    rows = []
    for rnd in (1, 2, 3):
        order = CONFIGS if rnd != 2 else CONFIGS[::-1]
        retry = []
        for cfg in order:
            label, row, problems = measure(rnd, cfg, passes[cfg[0]], 0)
            if row:
                rows.append(row)
            if problems:
                print(f"INVALID {label}: {problems}", flush=True)
                retry.append(cfg)
        for cfg in retry:
            label, row, problems = measure(rnd, cfg, passes[cfg[0]], 1)
            if row:
                rows.append(row)
            if problems:
                print(f"INVALID {label}: {problems}", flush=True)
    keys = list(rows[0].keys())
    with open("results/f32-energy.tsv", "w") as f:
        f.write("\t".join(keys) + "\n")
        for r in rows:
            f.write("\t".join(str(r[k]) for k in keys) + "\n")
    print("\n| config | valid runs | chars/s | net W | net µJ/char (mean) | range | gross µJ/char | test BPC |")
    print("|---|---|---|---|---|---|---|---|")
    for name, *_ in CONFIGS:
        v = [r for r in rows if r["config"] == name and r["valid"]]
        if not v:
            print(f"| {name} | 0 | | | | | | |")
            continue
        n = [r["net_j_per_char"] * 1e6 for r in v]
        mean = lambda xs: sum(xs) / len(xs)
        print(f"| {name} | {len(v)} | {mean([r['chars_per_s'] for r in v]):.0f} | "
              f"{mean([r['net_w'] for r in v]):.3f} | {mean(n):.3f} | {min(n):.3f}–{max(n):.3f} | "
              f"{mean([r['gross_j_per_char'] * 1e6 for r in v]):.3f} | {v[0]['test_bpc']:.4f} |")
    stats(rows, "f32")
    stats(rows, "f64")


def stats(rows, p):
    """Registered statistics: measured equal-quality ratio per SNN size."""
    mean = lambda xs: sum(xs) / len(xs)
    pt = {}
    for name in [c[0] for c in CONFIGS if c[0].endswith(p)]:
        v = [r for r in rows if r["config"] == name and r["valid"]]
        if v:
            pt[name] = (v[0]["test_bpc"], mean([r["net_j_per_char"] * 1e6 for r in v]))
    grus = sorted((pt[n] for n in pt if n.startswith("gru")), reverse=True)  # worst BPC first
    print("\n| SNN | test BPC | net µJ/char | GRU µJ/char at equal BPC | measured ratio | margin (≤ 0.5) |")
    print("|---|---|---|---|---|---|")
    for name in [n for n in pt if n.startswith("snn")]:
        bpc, e = pt[name]
        seg = [(g0, g1) for g0, g1 in zip(grus, grus[1:]) if g1[0] <= bpc <= g0[0]]
        if not seg:
            print(f"| {name} | {bpc:.4f} | {e:.2f} | outside the GRU range | | |")
            continue
        (b0, e0), (b1, e1) = seg[0]
        ge = math.exp(math.log(e0) + (b0 - bpc) / (b0 - b1) * (math.log(e1) - math.log(e0)))
        print(f"| {name} | {bpc:.4f} | {e:.2f} | {ge:.2f} | {e / ge:.3f} | {'met' if e / ge <= 0.5 else 'not met'} |")


main()
