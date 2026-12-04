"""Rung 4 measured energy on the Raspberry Pi.
Protocol: docs/15-rung4-trained-energy-preregistration.md.

usage: pi_energy5.py
Run from the repository root on the Mac. Needs the `rpi5-red` SSH alias and
the `fnb58` tool (the owner's fnb58-power skill). Writes
results/rung4t-energy/<label>.{json,csv,log} and results/rung4t-energy.tsv.
"""
import json
import math
import os
import re
import subprocess
import sys

FNB58 = os.path.expanduser("~/.claude/skills/fnb58-power/scripts/fnb58")
HOST, REMOTE_DIR, OUT = "rpi5-red", "claude-work/koopman-snn-lm", "results/rung4t-energy"
CONFIGS = [  # name, kind, weights, hidden (g_in is unused when loading)
    ("snn-Rtau", "snn-res-tau", "models/rung4/Rtau-s0.bin", "1"),
    ("snn-Dtau-s0", "snn-shared-tau", "models/rung4/Dtau-s0.bin", "1"),
    ("snn-Dtau-s1", "snn-shared-tau", "models/rung4/Dtau-s1.bin", "1"),
    ("snn-Dtau-s2", "snn-shared-tau", "models/rung4/Dtau-s2.bin", "1"),
    ("gru64", "gru64", "models/gru-64-s0.bin", "64"),
    ("gru128", "gru64", "models/gru-128-s0.bin", "128"),
]
MAX_IDLE_SD = 0.4
BENCH = re.compile(r"BENCH kind=\S+ chars=(\d+) seconds=([\d.]+) chars_per_s=(\d+) test_bpc=([\d.]+) mean_spikes=([\d.]+)")


def bench_cmd(kind, weights, arg, passes):
    return (f"cd {REMOTE_DIR} && ./target/release/infer_bench {kind} {weights} {arg} "
            f"data/text8-10M {passes}; vcgencmd get_throttled")


def calibrate():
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
    rc = subprocess.run([FNB58, "measure", "--host", HOST, "--label", label, "--out", OUT,
                         "--idle", "30", "--cooldown", "30", "--",
                         bench_cmd(kind, w, arg, passes)]).returncode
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
    with open("results/rung4t-energy.tsv", "w") as f:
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


main()
