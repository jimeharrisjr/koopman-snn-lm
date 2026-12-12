# GRU baselines at 20 epochs

## Per-seed results, 20 epochs

| hidden | rate | seed | valid | test | last-epoch gain |
|---|---|---|---|---|---|
| 32 | 0.003 | 0 | 2.5127 | 2.4730 | +0.0002 |
| 32 | 0.003 | 1 | 2.5087 | 2.4616 | +0.0002 |
| 32 | 0.003 | 2 | 2.5130 | 2.4632 | +0.0001 |
| 32 | 0.001 (not chosen) | 0 | 2.5581 | 2.5096 | |
| 64 | 0.003 | 0 | 2.2366 | 2.2138 | +0.0003 |
| 64 | 0.003 | 1 | 2.2366 | 2.2107 | +0.0002 |
| 64 | 0.003 | 2 | 2.2414 | 2.2084 | +0.0002 |
| 64 | 0.001 (not chosen) | 0 | 2.2984 | 2.2603 | |
| 128 | 0.003 | 0 | 2.0173 | 1.9973 | +0.0002 |
| 128 | 0.003 | 1 | 2.0097 | 1.9932 | +0.0002 |
| 128 | 0.003 | 2 | 2.0127 | 1.9948 | +0.0003 |
| 128 | 0.001 (not chosen) | 0 | 2.0586 | 2.0377 | |
| 292 | 0.003 | 0 | 1.8497 | 1.8348 | +0.0000 |
| 292 | 0.003 | 1 | 1.8438 | 1.8333 | -0.0002 |
| 292 | 0.003 | 2 | 1.8546 | 1.8406 | +0.0000 |
| 292 | 0.001 (not chosen) | 0 | 1.8800 | 1.8670 | |

## Gain from the longer schedule

| hidden | chosen rate | 10-epoch mean test | 20-epoch mean test | 20-epoch seed range | gain | larger seed range | under-trained by the rule |
|---|---|---|---|---|---|---|---|
| 32 | 0.003 | 2.4898 | 2.4659 | 0.0113 | +0.0239 | 0.0113 | yes |
| 64 | 0.003 | 2.2360 | 2.2109 | 0.0054 | +0.0251 | 0.0055 | yes |
| 128 | 0.003 | 2.0176 | 1.9951 | 0.0040 | +0.0225 | 0.0085 | yes |
| 292 | 0.003 | 1.8497 | 1.8362 | 0.0073 | +0.0134 | 0.0120 | yes |

## Equal-quality ledger ratio, both models at 20 epochs

| N | SNN mean test | SNN ledger nJ | GRU nJ at equal BPC | mean ratio | conservative ratio | margin (≤ 0.5) | mean ratio against 10-epoch GRUs (`docs/28`) |
|---|---|---|---|---|---|---|---|
| 128 | 2.3338 | 22.2 | 35.0 | 0.634 | 0.651 | not met | 0.562 |
| 256 | 2.1343 | 46.9 | 102.3 | 0.459 | 0.477 | met | 0.397 |
| 512 | 1.9974 | 96.2 | 235.4 | 0.409 | 0.421 | met | 0.332 |
| 1024 | 1.9424 | 194.4 | 407.2 | 0.477 | 0.511 | not met | 0.396 |

Conservative ratio at most 0.5 at 2 of 4 sizes: the ledger margin is NOT met at three quality levels by the registered reading.

Trend: mean ratio 0.459 at N = 256 and 0.477 at N = 1024; lower by -0.019 (threshold 0.05). The ratio does not improve with size by the rule.

## Matched parameters, both at 20 epochs (descriptive)

| SNN | GRU | SNN parameters | GRU parameters | SNN test | GRU test | SNN worse by | ledger ratio |
|---|---|---|---|---|---|---|---|
| 128 | 64 | 23451 | 19611 | 2.3338 | 2.2109 | +0.1229 | 0.346 |
| 256 | 128 | 79643 | 63771 | 2.1343 | 1.9951 | +0.1392 | 0.196 |
| 512 | 292 | 290331 | 289107 | 1.9974 | 1.8362 | +0.1612 | 0.081 |
