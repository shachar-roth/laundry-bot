# Move lab: 45 states with a fold (13 without), 7 moves

Mean true coverage gain of each move from the same start (oracle recognition, up to 3 moves per trial). In brackets: trials where the move could start / tried. **Bold**: the best move for the situation.

| situation | n | rod-over | rod-under | tuck | tuck-any | peel | peel1 | place | best per state |
|---|---|---|---|---|---|---|---|---|---|
| crumple: pants, on top, big (>=800) | 1 | +0.010 (1/1) | +0.020 (1/1) | - (0/1) | - (0/1) | +0.020 (1/1) | **+0.078 (1/1)** | -0.066 (1/1) | +0.078 |
| crumple: pants, on top, medium (300-800) | 4 | +0.002 (4/4) | +0.022 (4/4) | - (0/4) | -0.038 (1/4) | +0.042 (4/4) | +0.112 (4/4) | **+0.121 (4/4)** | +0.144 |
| crumple: pants, tucked, medium (300-800) | 1 | - (0/1) | - (0/1) | - (0/1) | **+0.007 (1/1)** | - (0/1) | -0.230 (1/1) | - (0/1) | +0.007 |
| crumple: pants, tucked, small (<300 cm2) | 1 | -0.040 (1/1) | -0.026 (1/1) | - (0/1) | - (0/1) | +0.102 (1/1) | **+0.103 (1/1)** | +0.052 (1/1) | +0.103 |
| crumple: shirt, on top, big (>=800) | 1 | - (0/1) | - (0/1) | -0.085 (1/1) | -0.010 (1/1) | +0.484 (1/1) | +0.459 (1/1) | **+0.514 (1/1)** | +0.514 |
| crumple: shirt, tucked, big (>=800) | 1 | - (0/1) | - (0/1) | -0.057 (1/1) | -0.075 (1/1) | - (0/1) | -0.169 (1/1) | **+0.056 (1/1)** | +0.056 |
| crumple: shirt, tucked, medium (300-800) | 1 | -0.063 (1/1) | +0.000 (1/1) | +0.122 (1/1) | **+0.217 (1/1)** | - (0/1) | - (0/1) | -0.004 (1/1) | +0.217 |
| crumple: shirt, tucked, small (<300 cm2) | 1 | -0.030 (1/1) | **-0.007 (1/1)** | -0.072 (1/1) | -0.085 (1/1) | - (0/1) | - (0/1) | -0.049 (1/1) | -0.007 |
| crumple: towel, on top, big (>=800) | 1 | +0.082 (1/1) | - (0/1) | -0.001 (1/1) | -0.001 (1/1) | +0.435 (1/1) | **+0.508 (1/1)** | +0.436 (1/1) | +0.508 |
| crumple: towel, tucked, big (>=800) | 1 | - (0/1) | - (0/1) | -0.032 (1/1) | +0.496 (1/1) | +0.389 (1/1) | -0.107 (1/1) | **+0.638 (1/1)** | +0.638 |
| crumple: towel, tucked, small (<300 cm2) | 2 | -0.007 (2/2) | **+0.033 (2/2)** | +0.003 (2/2) | -0.105 (2/2) | - (0/2) | - (0/2) | - (0/2) | +0.055 |
| planted: pants, on top, medium (300-800) | 3 | +0.074 (3/3) | -0.020 (3/3) | -0.059 (2/3) | -0.113 (3/3) | +0.182 (3/3) | +0.171 (3/3) | **+0.189 (3/3)** | +0.229 |
| planted: pants, on top, small (<300 cm2) | 4 | +0.010 (4/4) | -0.005 (4/4) | +0.017 (3/4) | -0.097 (4/4) | **+0.116 (4/4)** | +0.105 (4/4) | +0.106 (4/4) | +0.116 |
| planted: pants, tucked, medium (300-800) | 1 | -0.045 (1/1) | **+0.176 (1/1)** | +0.028 (1/1) | +0.114 (1/1) | - (0/1) | - (0/1) | - (0/1) | +0.176 |
| planted: pants, tucked, small (<300 cm2) | 2 | +0.012 (2/2) | +0.081 (2/2) | **+0.186 (2/2)** | +0.036 (2/2) | +0.074 (2/2) | +0.093 (2/2) | +0.117 (2/2) | +0.198 |
| planted: shirt, on top, big (>=800) | 1 | +0.092 (1/1) | -0.037 (1/1) | -0.011 (1/1) | -0.300 (1/1) | **+0.345 (1/1)** | +0.232 (1/1) | +0.345 (1/1) | +0.345 |
| planted: shirt, on top, medium (300-800) | 3 | +0.084 (3/3) | -0.022 (3/3) | -0.023 (3/3) | -0.145 (3/3) | +0.183 (3/3) | +0.165 (3/3) | **+0.188 (3/3)** | +0.196 |
| planted: shirt, on top, small (<300 cm2) | 3 | +0.069 (3/3) | -0.009 (3/3) | +0.007 (3/3) | -0.021 (3/3) | **+0.144 (3/3)** | +0.075 (3/3) | +0.102 (3/3) | +0.144 |
| planted: shirt, tucked, medium (300-800) | 3 | +0.027 (3/3) | **+0.163 (2/3)** | +0.114 (3/3) | +0.047 (3/3) | +0.041 (1/3) | +0.113 (1/3) | +0.071 (1/3) | +0.148 |
| planted: towel, on top, big (>=800) | 2 | +0.345 (2/2) | +0.006 (2/2) | -0.019 (1/2) | -0.010 (2/2) | **+0.345 (2/2)** | +0.241 (2/2) | +0.292 (2/2) | +0.408 |
| planted: towel, on top, medium (300-800) | 3 | +0.198 (3/3) | -0.022 (3/3) | - (0/3) | -0.016 (3/3) | +0.416 (3/3) | **+0.426 (3/3)** | +0.388 (3/3) | +0.434 |
| planted: towel, on top, small (<300 cm2) | 2 | **+0.096 (1/2)** | +0.002 (1/2) | +0.000 (2/2) | +0.001 (1/2) | +0.072 (1/2) | +0.072 (1/2) | +0.072 (1/2) | +0.048 |
| planted: towel, tucked, big (>=800) | 1 | -0.196 (1/1) | **+0.453 (1/1)** | +0.334 (1/1) | +0.318 (1/1) | - (0/1) | - (0/1) | - (0/1) | +0.453 |
| planted: towel, tucked, small (<300 cm2) | 2 | +0.105 (2/2) | +0.028 (2/2) | +0.060 (2/2) | **+0.194 (2/2)** | +0.008 (1/2) | +0.008 (1/2) | +0.008 (1/2) | +0.239 |

## Overall

**planted** (30 states):

- rod-over: mean +0.078 over 29 started, made it worse (< -0.02) in 8
- rod-under: mean +0.033 over 28 started, made it worse (< -0.02) in 8
- tuck: mean +0.044 over 24 started, made it worse (< -0.02) in 4
- tuck-any: mean -0.019 over 29 started, made it worse (< -0.02) in 13
- peel: mean +0.189 over 24 started, made it worse (< -0.02) in 0
- peel1: mean +0.168 over 24 started, made it worse (< -0.02) in 0
- place: mean +0.181 over 24 started, made it worse (< -0.02) in 0
- best move per state: mean +0.223; gains >= 0.02 in 29 of 30
  - folded area left, rod-over: 545 -> 365 cm2 (33% unfolded); final coverage 0.808
  - folded area left, rod-under: 548 -> 502 cm2 (8% unfolded); final coverage 0.758
  - folded area left, tuck: 487 -> 390 cm2 (20% unfolded); final coverage 0.812
  - folded area left, tuck-any: 547 -> 571 cm2 (-5% unfolded); final coverage 0.711
  - folded area left, peel: 565 -> 193 cm2 (66% unfolded); final coverage 0.905
  - folded area left, peel1: 558 -> 219 cm2 (61% unfolded); final coverage 0.883
  - folded area left, place: 562 -> 194 cm2 (66% unfolded); final coverage 0.897
  - folded area left, best: 531 -> 77 cm2 (86% unfolded); final coverage 0.960

**crumple** (15 states):

- rod-over: mean -0.004 over 11 started, made it worse (< -0.02) in 5
- rod-under: mean +0.014 over 10 started, made it worse (< -0.02) in 2
- tuck: mean -0.015 over 8 started, made it worse (< -0.02) in 4
- tuck-any: mean +0.030 over 10 started, made it worse (< -0.02) in 5
- peel: mean +0.177 over 9 started, made it worse (< -0.02) in 1
- peel1: mean +0.099 over 11 started, made it worse (< -0.02) in 3
- place: mean +0.172 over 12 started, made it worse (< -0.02) in 2
- best move per state: mean +0.187; gains >= 0.02 in 12 of 15
  - folded area left, rod-over: 758 -> 657 cm2 (13% unfolded); final coverage 0.631
  - folded area left, rod-under: 713 -> 646 cm2 (9% unfolded); final coverage 0.667
  - folded area left, tuck: 1045 -> 993 cm2 (5% unfolded); final coverage 0.546
  - folded area left, tuck-any: 1048 -> 882 cm2 (16% unfolded); final coverage 0.617
  - folded area left, peel: 1082 -> 393 cm2 (64% unfolded); final coverage 0.728
  - folded area left, peel1: 1196 -> 561 cm2 (53% unfolded); final coverage 0.647
  - folded area left, place: 1066 -> 331 cm2 (69% unfolded); final coverage 0.747
  - folded area left, best: 1006 -> 345 cm2 (66% unfolded); final coverage 0.775

## Unsolved: no move gained 0.02

- pants_crumple_s307 (20261205-193940-move_lab): seat, tucked, medium (300-800), start 0.592; best tuck-any 0.007
- shirt_crumple_s300 (20261205-193809-move_lab): bottom of body, tucked, small (<300 cm2), start 0.808; best rod-under -0.007
- towel_crumple_s305 (20261205-204246-move_lab): bottom right corner, tucked, small (<300 cm2), start 0.507; best rod-over 0.004
- towel_rand_over_s13 (20261205-193738-move_lab): top left corner, on top, small (<300 cm2), start 0.949; best tuck 0.0
